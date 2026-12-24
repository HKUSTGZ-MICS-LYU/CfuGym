"""Parallel single-submit benchmark runner.

The parent process only plans, launches isolated ``run-and-grade`` child
processes, monitors their public artifacts/events and collects a local
summary.  Each child owns its solver proxy, workspace and Zone B grade, so
there is no shared ``os.environ`` or logging state between concurrent jobs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time

from . import codex, egress_proxy, embench, llm_config, opencode, platform_snapshot, runs, storage


SCHEMA = "cfubench-benchmark/1"
BATCH_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")
EVENT_LINE_LIMIT = 4 * 1024 * 1024
POLL_INTERVAL = 0.25
CANCEL_GRACE_SECONDS = 15.0
USAGE_FIELDS = (
    "calls",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "total_tokens",
)
SCORE_CELL_SCALE = 100_000
VIVADO_FMAX_GAIN_CAP = 1.10
VIVADO_AREA_HALF_POINTS = 10.0
VIVADO_AREA_WEIGHTS = {'lut': 0.4, 'ff': 0.2, 'bram_36k': 0.2, 'dsp': 0.2}
VIVADO_PART_CAPACITIES = {
    'xcau25p-ffvb676-2-e': {'lut': 141_000, 'ff': 282_000, 'bram_36k': 300, 'dsp': 1_200},
}
KNOWN_STATUSES = (
    "passed",
    "failed",
    "invalid",
    "timeout",
    "agent_error",
    "no_submission",
    "infra_error",
    "cancelled",
)
_CODEX_STEP_TOOL_ITEMS = frozenset({
    "command_execution",
    "file_change",
    "mcp_tool_call",
    "web_search",
    "web_fetch",
    "collab_tool_call",
})


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + secrets.token_hex(4) + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.chmod(temp, 0o600)
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _int_or_none(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _known_status(value, fallback: str = "infra_error") -> str:
    return value if isinstance(value, str) and value in KNOWN_STATUSES else fallback


def select_tasks(args) -> tuple[str | None, list[str], dict | None]:
    """Resolve ``--preset``/``--tasks`` against the pinned catalog."""
    embench.check_suite()
    if getattr(args, "tasks", None):
        selected: list[str] = []
        for raw in str(args.tasks).split(","):
            name = raw.strip()
            if not name:
                raise ValueError("empty task in --tasks")
            if name not in embench.ALL_TASKS:
                raise ValueError(f"unknown Embench task: {name}")
            if name in selected:
                raise ValueError(f"duplicate task in --tasks: {name}")
            selected.append(name)
        if not selected:
            raise ValueError("--tasks must select at least one task")
        return None, selected, None
    preset = getattr(args, "preset", None) or "mini"
    return preset, list(embench.preset_tasks(preset)), embench.preset_weights(preset)


def _validate_common_args(args, tasks: list[str]) -> str:
    if not isinstance(args.jobs, int) or isinstance(args.jobs, bool) or not 1 <= args.jobs <= 64:
        raise ValueError("--jobs must be between 1 and 64")
    if not isinstance(args.repeats, int) or isinstance(args.repeats, bool) or args.repeats < 1:
        raise ValueError("--repeats must be a positive integer")
    if not isinstance(args.timeout, int) or isinstance(args.timeout, bool) or args.timeout < 1:
        raise ValueError("timeout must be positive")
    if (not isinstance(args.grade_timeout, int) or isinstance(args.grade_timeout, bool)
            or args.grade_timeout <= 0):
        raise ValueError("grade timeout must be a positive integer")
    if args.max_llm_calls < 0 or args.max_total_tokens < 0:
        raise ValueError("LLM budget limits must be non-negative")
    agent_name = getattr(args, "agent", "opencode")
    if agent_name == "codex":
        if getattr(args, "plan_first", False):
            raise ValueError("--plan-first is only supported for --agent opencode")
        if args.config is not None:
            raise ValueError(
                "--config is OpenCode-specific; for Codex use --llm-config, "
                "--codex-profile, --codex-copy-config, or --codex-args"
            )
        extra = codex.parse_extra_args(getattr(args, "codex_args", None))
        codex_spec = codex.resolve_codex_spec(
            getattr(args, "codex_bin", "codex"), extra_args=extra
        )
    else:
        codex_spec = None
    explicit_auth = getattr(args, "auth_mode", None)
    if args.llm_config:
        if explicit_auth == "host-login":
            raise ValueError("--auth-mode host-login cannot be combined with --llm-config")
        if args.config or args.model:
            raise ValueError("--llm-config cannot be combined with --config or --model")
        cfg = llm_config.load_config(embench.ROOT, args.llm_config)
        if not cfg.get("model"):
            raise ValueError("LLM config has no model")
        resolved_model = str(cfg["model"])
    elif agent_name == "codex":
        if explicit_auth == "proxy":
            raise ValueError("--auth-mode proxy requires --llm-config")
        if not args.allow_network and not getattr(args, "image", None):
            raise ValueError(
                "codex host-login mode requires --image (Docker --network none with "
                "host egress allowlist proxy) or --allow-network (open track)"
            )
        egress_proxy.parse_allowlist(getattr(args, "egress_allow", None))
        source_home = codex.default_codex_home(codex_spec, getattr(args, "codex_home", None))
        if not (source_home / "auth.json").is_file():
            raise ValueError(
                f"codex auth.json not found at {source_home / 'auth.json'}; "
                "run `codex login` first or pass --codex-home <dir>"
            )
        resolved_model = str(args.model or codex_spec.alias_model or "default")
    else:
        if explicit_auth == "proxy":
            raise ValueError("--auth-mode proxy requires --llm-config")
        if explicit_auth == "host-login":
            raise ValueError("--auth-mode host-login is currently supported only for --agent codex")
        if not embench.llm_budget_flags_are_default(args):
            raise ValueError("LLM budget flags require --llm-config")
        if not args.model or "/" not in args.model or args.model.startswith("-"):
            raise ValueError("expected provider/model, or use --llm-config")
        resolved_model = str(args.model)
    if not args.image:
        raise ValueError("--image is required")
    if args.prompt_file is not None and not Path(args.prompt_file).is_file():
        raise ValueError(f"prompt file does not exist: {args.prompt_file}")
    if args.config is not None and not Path(args.config).is_file():
        raise ValueError(f"config file does not exist: {args.config}")
    if args.vivado_slots is not None and (
        isinstance(args.vivado_slots, bool)
        or not isinstance(args.vivado_slots, int)
        or not 1 <= args.vivado_slots <= 16
    ):
        raise ValueError("--vivado-slots must be between 1 and 16")
    for name in tasks:
        embench.Task(
            name,
            args.hw_lang,
            args.cost_backend,
            fpga_part=args.fpga_part,
            target_frequency_mhz=args.target_frequency_mhz,
            max_yosys_cells=args.max_yosys_cells,
            eda_timeout=args.eda_timeout,
            vivado_threads=args.vivado_threads,
        )
    return resolved_model


def make_plan(args, tasks: list[str], *, now=None) -> tuple[str, Path, list["JobSpec"]]:
    """Allocate a batch ID and unique run IDs without creating directories."""
    explicit = getattr(args, "batch_id", None)
    if explicit is not None and not BATCH_ID_RE.fullmatch(explicit):
        raise ValueError("--batch-id must match [A-Za-z0-9_-]{1,40}")
    if now is None:
        now = time.gmtime()
    candidates = (
        [explicit]
        if explicit is not None
        else [
            f"bench-{time.strftime('%Y%m%d-%H%M%S', now)}-{secrets.token_hex(2)}"
            for _ in range(20)
        ]
    )
    for batch_id in candidates:
        try:
            batch_dir = runs.run_dir(f"{batch_id}-batch")
        except ValueError as exc:
            if explicit is not None:
                raise
            continue
        if batch_dir.exists():
            if explicit is not None:
                raise ValueError(f"benchmark batch already exists: {batch_id}") from None
            continue
        jobs: list[JobSpec] = []
        collision = False
        index = 0
        for task in tasks:
            for repeat in range(1, args.repeats + 1):
                suffix = "" if args.repeats == 1 else f"-r{repeat:02d}"
                run_id = f"{batch_id}-{task}{suffix}"
                try:
                    run_root = runs.run_dir(run_id)
                except ValueError:
                    if explicit is not None:
                        raise
                    collision = True
                    break
                if run_root.exists():
                    if explicit is not None:
                        raise ValueError(f"benchmark run already exists: {run_id}")
                    collision = True
                    break
                jobs.append(JobSpec(index=index, task=task, repeat=repeat, run_id=run_id))
                index += 1
            if collision:
                break
        if not collision:
            return batch_id, batch_dir, jobs
    raise ValueError("could not allocate a unique benchmark batch ID; pass --batch-id")


@dataclass(frozen=True)
class JobSpec:
    index: int
    task: str
    repeat: int
    run_id: str


def build_child_command(args, spec: JobSpec, image_id: str) -> list[str]:
    """Build the isolated ``run-and-grade`` command for one job."""
    executable = sys.executable or "python3"
    argv = [
        executable,
        "-B",
        "-m",
        "cfubench",
        "run-and-grade",
        "--task",
        spec.task,
        "--hw-lang",
        args.hw_lang,
        "--cost-backend",
        args.cost_backend,
        "--fpga-part",
        args.fpga_part,
        "--target-frequency-mhz",
        str(args.target_frequency_mhz),
        "--max-yosys-cells",
        str(args.max_yosys_cells),
        "--eda-timeout",
        str(args.eda_timeout),
        "--vivado-threads",
        str(args.vivado_threads),
        "--run-id",
        spec.run_id,
        "--agent",
        args.agent,
        "--opencode-bin",
        args.opencode_bin,
        "--max-llm-calls",
        str(args.max_llm_calls),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--timeout",
        str(args.timeout),
        "--image",
        image_id,
        "--grade-timeout",
        str(args.grade_timeout),
    ]
    if args.agent == "codex":
        argv += ["--codex-bin", str(getattr(args, "codex_bin", "codex"))]
        if getattr(args, "codex_home", None):
            argv += ["--codex-home", str(Path(args.codex_home).expanduser().resolve())]
        if getattr(args, "codex_profile", None):
            argv += ["--codex-profile", str(args.codex_profile)]
        if getattr(args, "codex_copy_config", False):
            argv.append("--codex-copy-config")
        if getattr(args, "codex_args", None):
            argv += ["--codex-args", str(args.codex_args)]
    if getattr(args, "auth_mode", None):
        argv += ["--auth-mode", str(args.auth_mode)]
    if getattr(args, "egress_allow", None):
        argv += ["--egress-allow", str(args.egress_allow)]
    if args.llm_config:
        selector = str(args.llm_config)
        selector_path = Path(selector).expanduser()
        if selector_path.is_file():
            selector = str(selector_path.resolve())
        argv += ["--llm-config", selector]
    if args.model:
        argv += ["--model", str(args.model)]
    if args.config:
        argv += ["--config", str(Path(args.config).expanduser().resolve())]
    if args.prompt_file:
        argv += ["--prompt-file", str(Path(args.prompt_file).expanduser().resolve())]
    if getattr(args, "plan_first", False):
        argv.append("--plan-first")
    if args.allow_network:
        argv.append("--allow-network")
    if args.vivado_slots is not None:
        argv += ["--vivado-slots", str(args.vivado_slots)]
    if getattr(args, "allow_platform_drift", False):
        argv.append("--allow-platform-drift")
    return argv


@dataclass
class EventTail:
    """Incremental parser for OpenCode's newline-delimited JSON event log."""

    path: Path
    offset: int = 0
    partial: bytes = b""
    steps: int = 0
    steps_finished: int = 0
    tool_calls: int = 0
    tool_counts: Counter = field(default_factory=Counter)
    last_tool: str | None = None
    tokens: dict = field(default_factory=lambda: {
        "input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0,
    })
    last_type: str | None = None
    last_finish_reason: str | None = None
    last_at_ms: float | None = None
    retries: int = 0
    error: bool = False
    _codex_wrappers: dict[str, bool] = field(default_factory=dict)
    _codex_open_actions: set[str] = field(default_factory=set)
    _codex_message_pending: bool = False
    _codex_last_item_type: str | None = None

    def poll(self) -> None:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read(4 * 1024 * 1024)
        except OSError:
            return
        if not chunk:
            return
        self.offset += len(chunk)
        data = self.partial + chunk
        lines = data.split(b"\n")
        self.partial = lines.pop()
        if len(self.partial) > EVENT_LINE_LIMIT:
            self.partial = b""
        for raw in lines:
            if not raw or len(raw) > EVENT_LINE_LIMIT:
                continue
            try:
                event = json.loads(raw.decode("utf-8", "replace"))
            except (ValueError, UnicodeError):
                continue
            if isinstance(event, dict):
                self._apply(event)

    def _codex_pair_wrapper(self) -> None:
        for wrapper_id in reversed(list(self._codex_wrappers)):
            if not self._codex_wrappers[wrapper_id]:
                self._codex_wrappers[wrapper_id] = True
                return

    def _codex_start_action(self, item_id: str | None) -> None:
        if item_id and item_id in self._codex_open_actions:
            return
        self._codex_pair_wrapper()
        self.steps += 1
        if item_id:
            self._codex_open_actions.add(item_id)
        self._codex_message_pending = False

    def _codex_finish_action(self, item_id: str | None) -> None:
        if item_id and item_id in self._codex_open_actions:
            self._codex_open_actions.remove(item_id)
            self.steps_finished += 1
            return
        self._codex_pair_wrapper()
        self.steps += 1
        self.steps_finished += 1
        self._codex_message_pending = False

    def _apply(self, event: dict) -> None:
        kind = event.get("type")
        part = event.get("part") if isinstance(event.get("part"), dict) else {}
        timestamp = event.get("timestamp")
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
            self.last_at_ms = float(timestamp)
        self.last_type = kind
        if kind == "step_start":
            self.steps += 1
        elif kind == "turn.started":
            self._codex_wrappers.clear()
            self._codex_open_actions.clear()
            self._codex_message_pending = False
            self._codex_last_item_type = None
        elif kind in ("item.started", "item.updated", "item.completed"):
            item = event.get("item") if isinstance(event.get("item"), dict) else {}
            item_type = item.get("type")
            item_id = item.get("id")
            item_id = item_id if isinstance(item_id, str) else None
            self._codex_last_item_type = item_type if isinstance(item_type, str) else None
            if kind == "item.started":
                if item_type == "tool_call":
                    if item_id:
                        self._codex_wrappers[item_id] = False
                elif item_type in _CODEX_STEP_TOOL_ITEMS:
                    self._codex_start_action(item_id)
            elif kind == "item.completed":
                if item_type == "agent_message":
                    self._codex_message_pending = True
                elif item_type == "tool_call":
                    paired = self._codex_wrappers.pop(item_id, None) if item_id else None
                    if paired is not True:
                        self.steps += 1
                        self.steps_finished += 1
                        self._codex_message_pending = False
                elif item_type in _CODEX_STEP_TOOL_ITEMS:
                    if item_type == "command_execution":
                        self.tool_calls += 1
                        self.tool_counts["shell"] += 1
                        self.last_tool = "shell"
                    elif item_type == "file_change":
                        self.tool_calls += 1
                        self.tool_counts["edit"] += 1
                        self.last_tool = "edit"
                    elif item_type == "mcp_tool_call":
                        tool = item.get("tool")
                        tool = tool if isinstance(tool, str) and tool else "mcp"
                        self.tool_calls += 1
                        self.tool_counts[tool] += 1
                        self.last_tool = tool
                    elif item_type in ("web_search", "web_fetch"):
                        self.tool_calls += 1
                        self.tool_counts[item_type] += 1
                        self.last_tool = item_type
                    self._codex_finish_action(item_id)
        elif kind == "turn.completed":
            if self._codex_message_pending:
                self.steps += 1
                self.steps_finished += 1
            self._codex_message_pending = False
            self._codex_wrappers.clear()
            self._codex_open_actions.clear()
            usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
            inp = usage.get("input_tokens")
            cached = usage.get("cached_input_tokens")
            outp = usage.get("output_tokens")
            if isinstance(inp, int) and not isinstance(inp, bool):
                self.tokens["input"] += inp
            if isinstance(cached, int) and not isinstance(cached, bool):
                self.tokens["cache_read"] += cached
            if isinstance(outp, int) and not isinstance(outp, bool):
                self.tokens["output"] += outp
        elif kind == "tool_use":
            tool = part.get("tool")
            tool = tool if isinstance(tool, str) and tool else "tool"
            self.tool_calls += 1
            self.tool_counts[tool] += 1
            self.last_tool = tool
        elif kind == "step_finish":
            self.steps_finished += 1
            reason = part.get("reason")
            self.last_finish_reason = reason if isinstance(reason, str) else None
            tokens = part.get("tokens") if isinstance(part.get("tokens"), dict) else {}
            for key in ("input", "output", "reasoning"):
                value = tokens.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    self.tokens[key] += value
            cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
            for key, target in (("read", "cache_read"), ("write", "cache_write")):
                value = cache.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    self.tokens[target] += value
        elif kind == "retry":
            self.retries += 1
        elif kind in ("error", "turn.failed"):
            self.error = True

    def phase(self) -> str:
        if self.error:
            return "agent error"
        if self.last_type == "step_finish":
            return "finishing" if self.last_finish_reason == "stop" else "waiting model"
        if self.last_type == "turn.completed":
            return "waiting model"
        if self.last_type in ("step_start", "text", "turn.started", "thread.started"):
            return "model"
        if self.last_type == "item.completed" and self._codex_last_item_type == "agent_message":
            return "model"
        if self.last_type in ("tool_use", "item.started", "item.updated", "item.completed"):
            return f"tool {self.last_tool or ''}".strip()
        if self.last_type == "retry":
            return "retry"
        return "starting"

    def live_tokens(self) -> int:
        return sum(self.tokens.values())


@dataclass
class JobState:
    spec: JobSpec
    proc: object | None = None
    slot: int | None = None
    started_at: float | None = None
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    tail: EventTail | None = None
    result: dict | None = None
    cancelled: bool = False
    last_slot_text: str | None = None


def _phase_for(state: JobState) -> str:
    if state.result is not None:
        return str(state.result.get("status", "done"))
    if state.proc is None:
        return "queued"
    run_root = runs.run_dir(state.spec.run_id)
    try:
        if any(run_root.glob("bench_*.json")):
            return "finishing"
    except OSError:
        pass
    if (run_root / "agent.json").exists():
        return "grading" if (run_root / "submission.json").exists() else "sealing"
    if state.tail is not None and state.tail.last_type is not None:
        return state.tail.phase()
    if run_root.exists():
        return "preparing"
    return "starting"


def _slot_text(state: JobState, now: float, repeats: int) -> str:
    title = state.spec.task + (f" r{state.spec.repeat}" if repeats > 1 else "")
    parts = [f"[{title}]", _phase_for(state)]
    detail: list[str] = []
    tail = state.tail
    if tail is not None and (tail.steps or tail.tool_calls):
        detail.append(f"step={tail.steps}")
        last = f" last={tail.last_tool}" if tail.last_tool else ""
        detail.append(f"tools={tail.tool_calls}{last}")
        live = tail.live_tokens()
        if live:
            detail.append(f"tok~{live}")
    if state.started_at is not None:
        detail.append(f"{max(0.0, now - state.started_at):.0f}s")
    if detail:
        parts.append(" ".join(detail))
    return " | ".join(parts)


class ProgressRenderer:
    """Single-owner multi-line status renderer (tqdm on a TTY, plain logs otherwise)."""

    def __init__(self, total: int, slots: int, *, enabled: bool, stream=None):
        self.total = total
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = bool(enabled)
        self._tqdm = None
        self.overall = None
        self.slot_bars = []
        self.last_slot_text: dict[int, str] = {}
        if self.enabled:
            try:
                import tqdm as tqdm_module
                self._tqdm = tqdm_module
                self.overall = tqdm_module.tqdm(
                    total=total,
                    desc="benchmark",
                    unit="run",
                    position=0,
                    leave=True,
                    file=self.stream,
                    dynamic_ncols=True,
                    mininterval=0.2,
                )
                self.slot_bars = [
                    tqdm_module.tqdm(
                        total=1,
                        position=1 + index,
                        leave=False,
                        file=self.stream,
                        bar_format="{desc}",
                        dynamic_ncols=True,
                        mininterval=0.2,
                    )
                    for index in range(slots)
                ]
            except ImportError:
                self.enabled = False
                self._tqdm = None
                self.overall = None
                self.slot_bars = []

    def line(self, text: str) -> None:
        if self.enabled and self._tqdm is not None:
            self._tqdm.tqdm.write(text, file=self.stream)
        else:
            print(text, file=self.stream, flush=True)

    def set_overall(self, done: int, counts: dict) -> None:
        if self.enabled and self.overall is not None:
            self.overall.n = done
            self.overall.set_postfix_str(
                f"pass={counts.get('passed', 0)} fail={counts.get('failed', 0)} "
                f"err={counts.get('infra_error', 0)}"
            )
            self.overall.refresh()

    def set_slot(self, slot: int, text: str) -> None:
        if slot < 0:
            return
        if self.enabled and slot < len(self.slot_bars):
            if self.last_slot_text.get(slot) != text:
                self.slot_bars[slot].set_description_str(text, refresh=True)
                self.last_slot_text[slot] = text
        else:
            key = " | ".join(text.split(" | ")[:2]) if text else ""
            if self.last_slot_text.get(slot) != key:
                if text:
                    print(text, file=self.stream, flush=True)
                self.last_slot_text[slot] = key

    def clear_slot(self, slot: int) -> None:
        if slot < 0:
            return
        if self.enabled and slot < len(self.slot_bars):
            self.slot_bars[slot].set_description_str("", refresh=True)
            self.last_slot_text[slot] = ""
        else:
            self.last_slot_text[slot] = ""

    def close(self) -> None:
        if self.enabled:
            for bar in self.slot_bars:
                try:
                    bar.close()
                except Exception:
                    pass
            if self.overall is not None:
                try:
                    self.overall.close()
                except Exception:
                    pass
            self.slot_bars = []
            self.overall = None


def _report_paths(run_root: Path) -> list[Path]:
    try:
        return sorted(
            (path for path in run_root.glob("bench_*.json") if path.is_file()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
    except OSError:
        return []


def _load_report(run_root: Path) -> tuple[Path | None, dict | None, str | None]:
    paths = _report_paths(run_root)
    if not paths:
        return None, None, None
    path = paths[0]
    data = _read_json(path)
    if not isinstance(data, dict):
        return path, None, "invalid_report"
    return path, data, None


def _load_usage(run_root: Path):
    data = _read_json(run_root / "llm_usage.json")
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    return dict(usage) if isinstance(usage, dict) else None


def _stderr_tail(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        data = path.read_bytes()[-4096:]
    except OSError:
        return None
    text = data.decode("utf-8", "replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    return lines[-1][:500]


def _metrics_from_report(report: dict | None) -> dict:
    report = report if isinstance(report, dict) else {}
    gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
    reference = gates.get("reference") if isinstance(gates.get("reference"), dict) else {}
    sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
    cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
    reference_cycles = _int_or_none(sim.get("reference_cycles"))
    if reference_cycles is None:
        reference_cycles = _int_or_none(reference.get("cycles"))
    num_cells = _int_or_none(cost.get("num_cells"))
    if num_cells is None and isinstance(cost.get("yosys_precheck"), dict):
        num_cells = _int_or_none(cost["yosys_precheck"].get("num_cells"))
    return {
        "reference_cycles": reference_cycles,
        "cfu_cycles": _int_or_none(sim.get("cfu_cycles")),
        "speedup_x100": _int_or_none(sim.get("speedup_x100")),
        "num_cells": num_cells,
        "correctness_ok": sim.get("correctness_ok") if isinstance(sim.get("correctness_ok"), bool) else None,
        "timing_ok": sim.get("timing_ok") if isinstance(sim.get("timing_ok"), bool) else None,
        "cost_ok": cost.get("ok") if isinstance(cost.get("ok"), bool) else None,
    }


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _reference_fmax(part, target_frequency_mhz):
    """Select the reviewed baseline Fmax, falling back to the target clock."""
    path = embench.ROOT / "leaderboard" / "vivado-baseline.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("baselines") if isinstance(data, dict) else None
        matches = [
            record for record in (records.values() if isinstance(records, dict) else [])
            if isinstance(record, dict)
            and record.get("part") == part
            and _finite(record.get("target_frequency_mhz")) == target_frequency_mhz
            and (_finite(record.get("fmax_mhz")) or 0) > 0
        ]
    except (OSError, ValueError):
        matches = []
    return _finite(matches[0].get("fmax_mhz")) if len(matches) == 1 else None


def _task_score(args, report: dict | None):
    """Return the reviewed task score, or None when a passed report is incomplete."""
    if not isinstance(report, dict):
        return 0.0
    if report.get("status") != "passed":
        return 0.0
    gates = report.get("gates") if isinstance(report.get("gates"), dict) else {}
    sim = gates.get("sim") if isinstance(gates.get("sim"), dict) else {}
    cost = gates.get("cost") if isinstance(gates.get("cost"), dict) else {}
    reference = _finite(sim.get("reference_cycles"))
    cfu = _finite(sim.get("cfu_cycles"))
    if reference is None or cfu is None or reference <= 0 or cfu <= 0:
        return None
    raw_speed = reference / cfu
    backend = report.get("cost_backend") or getattr(args, "cost_backend", "yosys")
    if backend != "vivado":
        cells = _finite(cost.get("num_cells"))
        if cells is None or cells < 0:
            return None
        return 100.0 * (1.0 - 1.0 / raw_speed) / (1.0 + cells / SCORE_CELL_SCALE)
    ppa = cost.get("ppa")
    if not isinstance(ppa, dict) or ppa.get("status") != "passed":
        return None
    soc = ppa.get("soc") if isinstance(ppa.get("soc"), dict) else {}
    timing = soc.get("timing") if isinstance(soc.get("timing"), dict) else {}
    setup = timing.get("setup") if isinstance(timing.get("setup"), dict) else {}
    hold = timing.get("hold") if isinstance(timing.get("hold"), dict) else {}
    setup_slack = _finite(setup.get("slack_ns"))
    hold_slack = _finite(hold.get("slack_ns"))
    if setup_slack is None or hold_slack is None or setup_slack < 0 or hold_slack < 0:
        return None
    part = ppa.get("part") or getattr(args, "fpga_part", None)
    target = _finite(ppa.get("target_frequency_mhz"))
    if target is None:
        target = _finite(getattr(args, "target_frequency_mhz", 100.0))
    if part not in VIVADO_PART_CAPACITIES or target is None or target <= 0:
        return None
    available = 1000.0 / target - setup_slack
    if available <= 0:
        return None
    fmax = 1000.0 / available
    ref_fmax = _reference_fmax(part, target) or target
    freq_factor = min(fmax / ref_fmax, VIVADO_FMAX_GAIN_CAP)
    effective = raw_speed * freq_factor
    area = ppa.get("cfu", {}).get("area") if isinstance(ppa.get("cfu"), dict) else None
    if not isinstance(area, dict):
        return None
    capacity = VIVADO_PART_CAPACITIES[part]
    used = {}
    for name in VIVADO_AREA_WEIGHTS:
        value = _finite(area.get(name))
        if value is None or value < 0:
            return None
        used[name] = value
    area_score = 100.0 * sum(
        VIVADO_AREA_WEIGHTS[name] * used[name] / capacity[name]
        for name in VIVADO_AREA_WEIGHTS
    )
    return 100.0 * max(0.0, 1.0 - 1.0 / effective) / (1.0 + area_score / VIVADO_AREA_HALF_POINTS)


def _candidate_identity(run_root: Path, report: dict | None) -> tuple[str | None, str | None]:
    candidate = report.get("candidate_digest") if isinstance(report, dict) else None
    task_digest = report.get("task_digest") if isinstance(report, dict) else None
    if isinstance(candidate, str) and isinstance(task_digest, str):
        return candidate, task_digest
    submission = _read_json(run_root / "submission.json")
    receipt = submission.get("receipt") if isinstance(submission, dict) else None
    if isinstance(receipt, dict):
        if not isinstance(candidate, str):
            candidate = receipt.get("candidate_digest") if isinstance(receipt.get("candidate_digest"), str) else None
        if not isinstance(task_digest, str):
            task_digest = receipt.get("task_digest") if isinstance(receipt.get("task_digest"), str) else None
    return candidate, task_digest


def _job_record(args, state: JobState, *, returncode: int | None, cancelled: bool,
                elapsed_s: float, keep_scratch: bool) -> dict:
    run_root = runs.run_dir(state.spec.run_id)
    report_path, report, report_error = _load_report(run_root)
    agent = _read_json(run_root / "agent.json")
    submission_exists = (run_root / "submission.json").exists()
    usage = _load_usage(run_root)
    candidate, task_digest = _candidate_identity(run_root, report)
    metrics = _metrics_from_report(report)
    evaluation_id = report.get("evaluation_id") if isinstance(report, dict) else None
    if not isinstance(evaluation_id, str) or not storage.EVALUATION_ID.fullmatch(evaluation_id):
        evaluation_id = None
    stage = report.get("stage") if isinstance(report, dict) else None
    reason = report.get("reason") if isinstance(report, dict) else None
    error = None
    if report is not None:
        status = _known_status(report.get("status"), "infra_error")
    elif cancelled:
        status = "cancelled"
        reason = "cancelled"
    else:
        agent_status = agent.get("status") if isinstance(agent, dict) else None
        exhausted = isinstance(usage, dict) and usage.get("budget_exhausted") is True
        if exhausted:
            status = "timeout" if agent_status == "timeout" else "agent_error"
            reason = "budget_exhausted"
            exhausted_reason = usage.get("exhausted_reason")
            error = (
                exhausted_reason
                if isinstance(exhausted_reason, str) and exhausted_reason
                else _stderr_tail(state.stderr_path)
            )
        elif agent_status == "timeout":
            status = "timeout"
            reason = "timeout"
        elif agent_status in ("agent_error", "oversized_event"):
            status = "agent_error"
            reason = agent_status
        elif submission_exists:
            status = "infra_error"
            reason = "grading_incomplete"
        elif agent_status == "completed":
            status = "no_submission"
            reason = "no_submission"
        else:
            status = "infra_error"
            reason = report_error or "no_report"
        if error is None:
            error = _stderr_tail(state.stderr_path)
    cleaned = False
    if not keep_scratch:
        try:
            storage.clean_heavy(run_root)
            cleaned = True
            if evaluation_id is not None:
                cost_backend = (
                    report.get("cost_backend")
                    if isinstance(report, dict) and isinstance(report.get("cost_backend"), str)
                    else args.cost_backend
                )
                storage.remove_evaluation_workspace(
                    embench.ROOT / "agents/generated/runs",
                    evaluation_id,
                    cost_backend=cost_backend,
                )
        except OSError:
            cleaned = False
    score = _task_score(args, report)
    report_budget = isinstance(report, dict) and report.get("budget_exhausted") is True
    usage_budget = isinstance(usage, dict) and usage.get("budget_exhausted") is True
    budget_exhausted = report_budget or usage_budget
    report_trigger = report.get("grade_trigger") if isinstance(report, dict) else None
    if report_trigger not in ("budget_exhausted", "timeout"):
        report_trigger = None
    grade_trigger = report_trigger
    if grade_trigger is None and budget_exhausted:
        grade_trigger = "budget_exhausted"
    if grade_trigger is None and status == "timeout":
        grade_trigger = "timeout"
    forced_grade = isinstance(report, dict) and report.get("forced_grade") is True
    return {
        "run_id": state.spec.run_id,
        "task": state.spec.task,
        "repeat": state.spec.repeat,
        "status": status,
        "stage": stage,
        "reason": reason,
        "candidate_digest": candidate,
        "task_digest": task_digest,
        "evaluation_id": evaluation_id,
        "report": f"{state.spec.run_id}/{report_path.name}" if report_path is not None else None,
        **metrics,
        "score": score,
        "budget_exhausted": budget_exhausted,
        "forced_grade": forced_grade,
        "grade_trigger": grade_trigger,
        "usage": usage,
        "elapsed_s": round(max(0.0, elapsed_s), 3),
        "exit_code": returncode,
        "cleaned": cleaned,
        "error": error,
        **runs.network_metadata(run_root),
    }


def _cancelled_record(spec: JobSpec) -> dict:
    return {
        "run_id": spec.run_id,
        "task": spec.task,
        "repeat": spec.repeat,
        "status": "cancelled",
        "stage": None,
        "reason": "cancelled",
        "candidate_digest": None,
        "task_digest": None,
        "evaluation_id": None,
        "report": None,
        "reference_cycles": None,
        "cfu_cycles": None,
        "speedup_x100": None,
        "num_cells": None,
        "score": None,
        "budget_exhausted": False,
        "forced_grade": False,
        "grade_trigger": None,
        "correctness_ok": None,
        "timing_ok": None,
        "cost_ok": None,
        "usage": None,
        "elapsed_s": 0.0,
        "exit_code": None,
        "cleaned": False,
        "error": None,
        "network_mode": None,
        "network_track": None,
        "web_tools_used": [],
        "taint_reasons": [],
        "tainted": False,
    }


def _usage_totals(results: list[dict]) -> tuple[dict, bool]:
    totals = dict.fromkeys(USAGE_FIELDS, 0)
    complete = bool(results)
    for record in results:
        usage = record.get("usage")
        if not isinstance(usage, dict):
            complete = False
            continue
        for key in USAGE_FIELDS:
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                totals[key] += value
            else:
                complete = False
    return totals, complete


def _aggregate_status(results: list[dict], cancelled: bool) -> str:
    if cancelled:
        return "failed"
    statuses = [record.get("status") for record in results]
    if statuses and all(status == "passed" for status in statuses):
        return "passed"
    if any(status == "infra_error" for status in statuses):
        return "infra_error"
    return "failed"


def _counts(results: list[dict]) -> dict:
    counts = Counter({status: 0 for status in KNOWN_STATUSES})
    for record in results:
        status = record.get("status")
        counts[status if isinstance(status, str) else "infra_error"] += 1
    counts["total"] = len(results)
    counts["completed"] = sum(
        1 for record in results
        if record.get("status") not in ("queued", "running")
    )
    return counts


def _score_total(results: list[dict], tasks: list[str], weights: dict | None,
                 *, final: bool):
    if not final or not tasks:
        return None
    by_task = {task: [] for task in tasks}
    for record in results:
        task = record.get("task")
        if task in by_task:
            by_task[task].append(record)
    task_scores = {}
    for task in tasks:
        values = []
        for record in by_task[task]:
            value = record.get("score")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                if record.get("status") in ("queued", "running"):
                    continue
                value = 0.0
            if not math.isfinite(float(value)):
                return None
            values.append(float(value))
        if not values:
            return None
        task_scores[task] = sum(values) / len(values)
    if not isinstance(weights, dict):
        return sum(task_scores.values()) / len(tasks)
    denominator = sum(weights.get(task, 1) for task in tasks)
    if denominator <= 0:
        return None
    return sum(task_scores[task] * weights.get(task, 1) for task in tasks) / denominator


def _summary(
    args,
    plan: tuple[str, Path, list[JobSpec]],
    *,
    preset: str | None,
    tasks: list[str],
    weights: dict | None,
    model: str,
    image_digest: str,
    platform_digest: str,
    states: dict[str, JobState],
    started_at: str,
    started_mono: float,
    clock,
    final: bool,
    cancelled: bool,
) -> dict:
    batch_id, batch_dir, jobs = plan
    results = []
    for spec in jobs:
        state = states[spec.run_id]
        if state.result is not None:
            results.append(dict(state.result))
        else:
            if cancelled:
                record = _cancelled_record(spec)
            else:
                record = {
                    **_cancelled_record(spec),
                    "status": "running" if state.proc is not None else "queued",
                    "reason": None,
                }
            results.append(record)
    counts = _counts(results)
    usage_totals, usage_complete = _usage_totals(results)
    if final:
        status = _aggregate_status(results, cancelled)
        finished_at = _utc_now()
    else:
        status = "running"
        finished_at = None
    summary_path = batch_dir / "summary.json"
    return {
        "schema": SCHEMA,
        "status": status,
        "cancelled": bool(cancelled),
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "result": str(summary_path),
        "preset": preset,
        "tasks": list(tasks),
        "weights": dict(weights) if isinstance(weights, dict) else None,
        "repeats": args.repeats,
        "jobs": args.jobs,
        "per_job_budget": {
            "max_llm_calls": args.max_llm_calls,
            "max_total_tokens": args.max_total_tokens,
        },
        "config": {
            "agent": args.agent,
            "auth_mode": (
                "proxy" if args.llm_config
                else ("host_login" if args.agent == "codex" else None)
            ),
            "plan_first": bool(getattr(args, "plan_first", False)),
            "llm_config": getattr(args, "llm_config", None),
            "model": model,
            "hw_lang": args.hw_lang,
            "cost_backend": args.cost_backend,
            "image": args.image,
            "image_digest": image_digest,
            "platform_manifest_digest": platform_digest,
            "allow_network": bool(args.allow_network),
            "network_mode": (
                "host" if args.allow_network
                else ("proxy_only" if args.llm_config
                      else ("egress_allowlist" if args.agent == "codex" else "none"))
            ),
            "network_track": "open" if args.allow_network else "closed",
            "timeout": args.timeout,
            "grade_timeout": args.grade_timeout,
        },
        "counts": counts,
        "score_total": _score_total(results, tasks, weights, final=final),
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_s": round(max(0.0, clock() - started_mono), 3),
        "usage_totals": usage_totals,
        "usage_complete": usage_complete,
        "results": results,
    }


def _write_summary(plan, summary: dict) -> None:
    _write_json_atomic(plan[1] / "summary.json", summary)


def _spawn_job(args, spec: JobSpec, image_id: str, batch_dir: Path, slot: int, *,
               spawn, clock) -> JobState:
    state = JobState(spec=spec, slot=slot, started_at=clock())
    state.tail = EventTail(runs.run_dir(spec.run_id) / "events.jsonl")
    argv = build_child_command(args, spec, image_id)
    log_dir = batch_dir / "logs"
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    state.stdout_path = log_dir / f"{spec.run_id}.stdout.log"
    state.stderr_path = log_dir / f"{spec.run_id}.stderr.log"
    try:
        with _open_private_binary(state.stdout_path) as out, \
             _open_private_binary(state.stderr_path) as err:
            state.proc = spawn(
                argv,
                cwd=str(embench.ROOT),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
    except (OSError, ValueError) as exc:
        state.result = {
            **_cancelled_record(spec),
            "status": "infra_error",
            "reason": "spawn_failed",
            "error": str(exc)[:500],
            "elapsed_s": round(max(0.0, clock() - state.started_at), 3),
        }
        state.proc = None
    return state


def _open_private_binary(path: Path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    return os.fdopen(fd, "wb")


def _stop_active(active: dict[str, JobState], *, grace: float,
                 clock, sleep) -> None:
    for state in active.values():
        proc = state.proc
        if proc is None or proc.poll() is not None:
            continue
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except (OSError, ProcessLookupError, AttributeError):
            pass
    deadline = clock() + grace
    while any(state.proc is not None and state.proc.poll() is None for state in active.values()):
        if clock() >= deadline:
            break
        for state in active.values():
            if state.tail is not None:
                state.tail.poll()
        sleep(0.05)
    for state in active.values():
        proc = state.proc
        if proc is None or proc.poll() is not None:
            continue
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError, AttributeError):
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass


def _dispatch_summary(
    args,
    plan: tuple[str, Path, list[JobSpec]],
    *,
    preset: str | None,
    tasks: list[str],
    weights: dict | None,
    model: str,
    image_digest: str,
    platform_digest: str,
    spawn=None,
    stream=None,
    sleep=None,
    clock=None,
) -> dict:
    batch_id, batch_dir, jobs = plan
    spawn = spawn or subprocess.Popen
    stream = stream if stream is not None else sys.stderr
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    started_at = _utc_now()
    started_mono = clock()
    states = {spec.run_id: JobState(spec=spec) for spec in jobs}
    slots = min(args.jobs, len(jobs))
    progress_enabled = (
        not getattr(args, "no_progress", False)
        and bool(getattr(stream, "isatty", lambda: False)())
    )
    renderer = ProgressRenderer(len(jobs), slots, enabled=progress_enabled, stream=stream)
    active: dict[str, JobState] = {}
    next_index = 0
    stop_flag = False
    cancelled = False
    old_handlers = {}

    def handle_signal(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    def summary_now(*, final: bool) -> dict:
        return _summary(
            args,
            plan,
            preset=preset,
            tasks=tasks,
            weights=weights,
            model=model,
            image_digest=image_digest,
            platform_digest=platform_digest,
            states=states,
            started_at=started_at,
            started_mono=started_mono,
            clock=clock,
            final=final,
            cancelled=cancelled,
        )

    def free_slot() -> int:
        used = {state.slot for state in active.values() if state.slot is not None}
        for candidate in range(slots):
            if candidate not in used:
                return candidate
        return 0

    def finish_state(state: JobState, returncode: int | None, *, interrupted: bool = False) -> None:
        if state.started_at is not None:
            elapsed = clock() - state.started_at
        else:
            elapsed = 0.0
        if state.result is None:
            record = _job_record(
                args,
                state,
                returncode=returncode,
                cancelled=interrupted,
                elapsed_s=elapsed,
                keep_scratch=bool(getattr(args, "keep_scratch", False)),
            )
        else:
            record = state.result
        state.result = record
        counts = _counts([
            states[spec.run_id].result if states[spec.run_id].result is not None
            else {"status": "cancelled" if interrupted else "queued"}
            for spec in jobs
        ])
        reason = (
            f" ({record['reason']})"
            if record.get("reason") and record["status"] != "passed"
            else ""
        )
        score = record.get("score")
        score_text = (f"{score:.2f}" if isinstance(score, (int, float))
                      and not isinstance(score, bool) else "N/A")
        renderer.line(
            f"[{len([s for s in states.values() if s.result is not None])}/{len(jobs)}] "
            f"{record['run_id']}: {record['status']}{reason} "
            f"score={score_text} "
            f"speedup_x100={record.get('speedup_x100')} "
            f"num_cells={record.get('num_cells')} elapsed_s={record['elapsed_s']}"
        )
        if state.slot is not None:
            renderer.clear_slot(state.slot)
        renderer.set_overall(
            sum(1 for s in states.values() if s.result is not None), counts
        )
        _write_summary(plan, summary_now(final=False))

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.signal(sig, handle_signal)
        except (ValueError, OSError):
            pass
    try:
        try:
            batch_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
            (batch_dir / "logs").mkdir(mode=0o700, exist_ok=False)
        except OSError as exc:
            raise ValueError(f"cannot create benchmark batch directory: {exc}") from exc
        _write_summary(plan, summary_now(final=False))
        while next_index < len(jobs) or active:
            if stop_flag:
                break
            while (not stop_flag and next_index < len(jobs)
                   and len(active) < slots):
                spec = jobs[next_index]
                next_index += 1
                state = states[spec.run_id]
                slot = free_slot()
                state = _spawn_job(
                    args, spec, image_digest, batch_dir, slot, spawn=spawn, clock=clock
                )
                states[spec.run_id] = state
                if state.proc is None:
                    finish_state(state, None)
                    continue
                active[spec.run_id] = state
            now = clock()
            for run_id, state in list(active.items()):
                if state.tail is not None:
                    state.tail.poll()
                proc = state.proc
                try:
                    returncode = proc.poll() if proc is not None else None
                except OSError:
                    returncode = None
                if returncode is not None:
                    state.tail.poll() if state.tail is not None else None
                    finish_state(state, returncode)
                    active.pop(run_id, None)
                    continue
                if state.slot is not None:
                    renderer.set_slot(
                        state.slot, _slot_text(state, now, args.repeats)
                    )
            counts = _counts([
                states[spec.run_id].result
                if states[spec.run_id].result is not None
                else {
                    "status": "running" if spec.run_id in active else "queued",
                }
                for spec in jobs
            ])
            renderer.set_overall(
                sum(1 for state in states.values() if state.result is not None),
                counts,
            )
            if stop_flag:
                break
            if active or next_index < len(jobs):
                sleep(POLL_INTERVAL)
        if stop_flag:
            cancelled = True
            _stop_active(active, grace=CANCEL_GRACE_SECONDS, clock=clock, sleep=sleep)
            for run_id, state in list(active.items()):
                if state.tail is not None:
                    state.tail.poll()
                proc = state.proc
                returncode = None
                if proc is not None:
                    try:
                        returncode = proc.poll()
                    except OSError:
                        returncode = None
                if state.result is None:
                    finish_state(state, returncode, interrupted=True)
                active.pop(run_id, None)
            for spec in jobs[next_index:]:
                state = states[spec.run_id]
                if state.result is None and state.proc is None:
                    state.result = _cancelled_record(spec)
            _write_summary(plan, summary_now(final=False))
        final_summary = summary_now(final=True)
        _write_summary(plan, final_summary)
        if final_summary.get("score_total") is not None:
            renderer.line(f"total_score: {final_summary['score_total']:.2f}")
        return final_summary
    except BaseException:
        if active:
            _stop_active(active, grace=CANCEL_GRACE_SECONDS, clock=clock, sleep=sleep)
        raise
    finally:
        renderer.close()
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def dispatch(args, *, spawn=None, stream=None, sleep=None, clock=None) -> dict:
    preset, tasks, weights = select_tasks(args)
    model = _validate_common_args(args, tasks)
    plan = make_plan(args, tasks)
    try:
        snapshot = platform_snapshot.ensure_snapshot()
        image_digest = opencode.docker_image_digest(
            args.image,
            platform_digest=None if getattr(args, "allow_platform_drift", False) else snapshot.digest,
        )
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        raise ValueError(str(exc)) from exc
    return _dispatch_summary(
        args,
        plan,
        preset=preset,
        tasks=tasks,
        weights=weights,
        model=model,
        image_digest=image_digest,
        platform_digest=snapshot.digest,
        spawn=spawn,
        stream=stream,
        sleep=sleep,
        clock=clock,
    )


__all__ = [
    "SCHEMA",
    "EventTail",
    "JobSpec",
    "ProgressRenderer",
    "build_child_command",
    "dispatch",
    "make_plan",
    "select_tasks",
]
