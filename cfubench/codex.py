"""Run Codex CLI (including custom aliases and host-login) in a managed sandbox."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time
from uuid import uuid4

from . import opencode, runs


CODEX_DIST_TARGET = "/opt/codex-dist"
CODEX_BIN_TARGET = "/opt/codex-bin"
CODEX_CONFIG_TARGET = "/config/codex-config.toml"
MODEL_HOOK_CONTAINER = "/home/agent/.codex/cfubench_model_hook.py"
MODEL_LOG_CONTAINER = "/home/agent/.codex/cfubench_model_requests.jsonl"
_ALIAS_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,200}")
_UNSAFE_SHELL_RE = re.compile(r"[|;&<>()`]|\$\(")
_PROFILE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")

_MODEL_HOOK_SCRIPT = r'''#!/usr/bin/python3
import json
import os
import sys
import time

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfubench_model_requests.jsonl")
MAX_CALLS = __MAX_CALLS__
MAX_TOKENS = __MAX_TOKENS__
TIMEOUT_S = __TIMEOUT_S__
START_EPOCH = __START_EPOCH__
BUDGET_TIER_ACTIONS = {
    25: "Continue productive work, but keep exploratory loops short and avoid unnecessary repeated checks.",
    50: "Prioritize converging: avoid repeated full-task selftests or broad exploration, keep only essential checks, and move toward a valid candidate.",
    75: "Enter the finalization window: stop opening new design directions, verify the best candidate, and prepare to call `bench submit`.",
    90: "Urgent: seal the best valid candidate with `bench submit` now and avoid further optimization.",
}


def _append(record):
    data = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _usage():
    calls = 0
    tokens = 0
    try:
        with open(LOG, "r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("kind") != "post":
                    continue
                calls += 1
                usage = event.get("token_usage")
                if not isinstance(usage, dict):
                    continue
                total = usage.get("total_tokens")
                if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
                    tokens += total
                else:
                    inp = usage.get("input_tokens")
                    outp = usage.get("output_tokens")
                    if isinstance(inp, int) and not isinstance(inp, bool) and inp >= 0:
                        tokens += inp
                    if isinstance(outp, int) and not isinstance(outp, bool) and outp >= 0:
                        tokens += outp
    except OSError:
        pass
    return calls, tokens


def _last_reminder_tier():
    tier = 0
    try:
        with open(LOG, "r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("kind") != "reminder":
                    continue
                value = event.get("tier")
                if isinstance(value, int) and not isinstance(value, bool):
                    tier = max(tier, value)
    except OSError:
        pass
    return tier


try:
    raw = sys.stdin.read()
    event = json.loads(raw) if raw.strip() else {}
except (ValueError, OSError):
    event = {}
if not isinstance(event, dict):
    event = {}
name = event.get("hook_event_name")
if name == "PreModelRequest":
    calls, tokens = _usage()
    reason = ""
    if MAX_CALLS > 0 and calls >= MAX_CALLS:
        reason = "max_llm_calls reached (%d/%d)" % (calls, MAX_CALLS)
    elif MAX_TOKENS > 0 and tokens >= MAX_TOKENS:
        reason = "max_total_tokens reached (%d/%d)" % (tokens, MAX_TOKENS)
    if reason:
        _append({"kind": "blocked", "reason": reason})
        # Keep the model request from starting while the host supervisor
        # observes the block event and terminates this turn.
        time.sleep(30)
elif name == "PostToolUse":
    calls, tokens = _usage()
    ratios = []
    if MAX_CALLS > 0:
        ratios.append(calls / float(MAX_CALLS))
    if MAX_TOKENS > 0:
        ratios.append(tokens / float(MAX_TOKENS))
    if TIMEOUT_S > 0:
        ratios.append(max(0.0, (time.time() - START_EPOCH) / float(TIMEOUT_S)))
    progress = max(ratios) if ratios else 0.0
    tier = 0
    if progress >= 0.25:
        tier = 25
    if progress >= 0.50:
        tier = 50
    if progress >= 0.75:
        tier = 75
    if progress >= 0.90:
        tier = 90
    if tier and tier > _last_reminder_tier():
        _append({"kind": "reminder", "tier": tier})
        notice = (
            f"[cfubench host budget reminder] Host budget progress has reached the {tier}% "
            "consumed milestone across wall-clock time, total tokens, or LLM calls. "
            "This is a host-injected context notice, not a user request. "
            f"{BUDGET_TIER_ACTIONS[tier]} "
            "Do not hard-code expected results or weaken verification."
        )
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": notice,
            },
        }), flush=True)
elif name == "PostModelRequest":
    _append({
        "kind": "post",
        "status": event.get("status"),
        "token_usage": event.get("token_usage"),
        "turn_id": event.get("turn_id"),
        "request_id": event.get("request_id"),
        "attempt_number": event.get("attempt_number"),
        "response_id": event.get("response_id"),
    })
sys.exit(0)
'''

# Only forward safe, non-secret env vars parsed from a user wrapper/alias.
_ALLOWED_ALIAS_ENV = frozenset({
    "CODEX_HOME",
    "CODEX_OSS_BASE_URL",
    "CODEX_OSS_PORT",
})
_HOST_PROXY_WRAPPERS = frozenset({
    "graftcp",
    "gcp",
    "proxychains",
    "proxychains4",
    "tsocks",
})
_BLOCKED_ALIAS_FLAGS = frozenset({
    "--dangerously-bypass-approvals-and-sandbox",
    "--json",
    "--ephemeral",
    "--skip-git-repo-check",
})
_VALUE_FLAGS = frozenset({
    "-m", "--model", "-p", "--profile", "-c", "--config",
    "--effort", "--verbosity", "--reasoning-summary",
    "--service-tier", "--approvals-reviewer",
})
_RESUME_UNSUPPORTED_FLAGS = frozenset({
    "-C", "--cd", "--no-read-memories", "--read-memories",
    "--add-dir", "--worktree", "-s", "--sandbox", "--approve-for-me",
})
_RESUME_UNSUPPORTED_VALUE_FLAGS = frozenset({
    "-C", "--cd", "--add-dir", "-s", "--sandbox",
})


@dataclass(frozen=True)
class CodexSpec:
    """Resolved Codex executable plus any safe overrides from an alias/wrapper."""

    selector: str
    executable: Path
    mount_dir: Path | None = None
    extra_args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    source_kind: str = "binary"  # binary | npm_native | wrapper | alias
    alias_model: str | None = None
    alias_profile: str | None = None
    alias_codex_home: Path | None = None
    host_wrappers: tuple[str, ...] = ()


def _is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _is_codex_js(path: Path) -> bool:
    if path.suffix == ".js" and path.name == "codex.js":
        return True
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:200]
    except OSError:
        return False
    return head.startswith("#!/usr/bin/env node") and "codex" in path.name.lower()


def _resolve_npm_native_dir(js_path: Path) -> tuple[Path, Path] | None:
    """Resolve an npm ``bin/codex.js`` entrypoint to its vendored musl binary dir."""
    resolved = js_path.resolve()
    pkg_root = resolved.parent.parent
    arch = os.uname().machine
    if arch in ("x86_64", "amd64"):
        pkg_arch, triple = "x64", "x86_64-unknown-linux-musl"
    elif arch in ("aarch64", "arm64"):
        pkg_arch, triple = "arm64", "aarch64-unknown-linux-musl"
    else:
        return None
    candidates = [
        pkg_root / "node_modules" / "@openai" / f"codex-linux-{pkg_arch}" / "vendor" / triple,
        pkg_root / "vendor" / triple,
    ]
    for vendor_dir in candidates:
        binary = vendor_dir / "bin" / "codex"
        if binary.is_file() and _is_elf(binary):
            return vendor_dir.resolve(), binary.resolve()
    return None


def _parse_shell_command(command: str, *, source: str) -> tuple[dict[str, str], str, list[str], tuple[str, ...]]:
    """Parse ``[exec] [gcp/graftcp] [env] [KEY=VAL ...] <target> [args...]`` safely."""
    text = command.strip()
    if not text:
        raise ValueError(f"empty codex {source}")
    if _UNSAFE_SHELL_RE.search(text):
        raise ValueError(
            f"codex {source} uses unsupported shell syntax (pipes, redirects, or substitutions); "
            "pass --codex-bin /path/to/codex with --codex-home / --codex-args instead"
        )
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ValueError(f"invalid quoting in codex {source}: {exc}") from exc
    idx = 0
    env: dict[str, str] = {}
    wrappers: list[str] = []
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("exec", "env"):
            idx += 1
            continue
        if Path(tok).name in _HOST_PROXY_WRAPPERS:
            wrappers.append(Path(tok).name)
            idx += 1
            if idx < len(tokens) and tokens[idx].startswith("-"):
                raise ValueError(
                    f"codex {source} passes flags to host proxy wrapper {tok!r}; "
                    "pass --codex-bin codex and wrap `cfubench` with `gcp`/`graftcp` instead"
                )
            continue
        match = _ENV_ASSIGN_RE.match(tok)
        if match:
            key, value = match.group(1), match.group(2)
            if key in _ALLOWED_ALIAS_ENV:
                env[key] = value
            idx += 1
            continue
        break
    if idx >= len(tokens):
        raise ValueError(f"codex {source} has no target command")
    target = tokens[idx]
    args = [item for item in tokens[idx + 1:] if item != "$@" and item != "$*"]
    return env, target, args, tuple(wrappers)


def _parse_wrapper_script(path: Path) -> tuple[dict[str, str], str, list[str]] | None:
    """Extract env/target/args from a simple POSIX wrapper script."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("#!"):
        return None
    if "node" in lines[0]:
        return None
    env: dict[str, str] = {}
    exec_line = None
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped in ("set -e", "set -u", "set -eu", "set -euo pipefail"):
            continue
        if stripped.startswith("export "):
            assignment = stripped[len("export "):].strip()
            match = _ENV_ASSIGN_RE.match(assignment)
            if not match:
                return None
            key, val = match.group(1), match.group(2)
            try:
                parsed = shlex.split(val)
                val = parsed[0] if len(parsed) == 1 else val
            except ValueError:
                pass
            if key in _ALLOWED_ALIAS_ENV:
                env[key] = val
            continue
        if exec_line is not None:
            return None
        exec_line = stripped
    if exec_line is None:
        return None
    parsed_env, target, args, wrappers = _parse_shell_command(exec_line, source=f"wrapper {path}")
    return {**env, **parsed_env}, target, args, wrappers


def _lookup_shell_alias(name: str) -> str | None:
    """Resolve an interactive shell alias (e.g. ``codexp``) without executing it."""
    if not _ALIAS_NAME_RE.fullmatch(name):
        return None
    bash = shutil.which("bash")
    if bash:
        try:
            proc = subprocess.run(
                [bash, "-ic", f"alias -- {shlex.quote(name)}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                prefix = f"alias {name}="
                for line in reversed(proc.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith(prefix):
                        value = line[len(prefix):]
                        parts = shlex.split(value)
                        if parts:
                            return parts[0]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    zsh = shutil.which("zsh")
    if zsh:
        try:
            proc = subprocess.run(
                [zsh, "-ic", f"alias -- {shlex.quote(name)}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                prefix = f"{name}="
                for line in reversed(proc.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith(prefix):
                        value = line[len(prefix):]
                        parts = shlex.split(value)
                        if parts:
                            return parts[0]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _extract_alias_metadata(args: list[str]) -> tuple[str | None, str | None, list[str]]:
    """Pull model/profile out of extra args while preserving remaining flags."""
    model = None
    profile = None
    cleaned: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in ("-m", "--model") and idx + 1 < len(args):
            model = args[idx + 1]
            idx += 2
            continue
        if tok.startswith("--model="):
            model = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok in ("-p", "--profile") and idx + 1 < len(args):
            profile = args[idx + 1]
            idx += 2
            continue
        if tok.startswith("--profile="):
            profile = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok in _BLOCKED_ALIAS_FLAGS:
            idx += 1
            continue
        cleaned.append(tok)
        idx += 1
    return model, profile, cleaned


def _expand_home(raw: str) -> Path:
    return Path(os.path.expandvars(raw)).expanduser()


def resolve_codex_spec(
    selector: str = "codex",
    *,
    extra_args: tuple[str, ...] | list[str] = (),
    lookup_alias: bool = True,
    _seen: frozenset[str] = frozenset(),
) -> CodexSpec:
    """Resolve a codex binary path, npm wrapper, shell wrapper, or shell alias."""
    raw = str(selector or "codex").strip()
    if not raw:
        raise ValueError("codex binary/alias selector must not be empty")
    if raw in _seen:
        raise ValueError(f"cyclic codex alias/wrapper reference: {raw}")
    seen = _seen | {raw}

    candidate = Path(raw).expanduser()
    resolved_path: Path | None = None
    if candidate.is_file():
        resolved_path = candidate
    else:
        found = shutil.which(raw)
        if found:
            resolved_path = Path(found)

    if resolved_path is None:
        if lookup_alias:
            alias_cmd = _lookup_shell_alias(raw)
            if alias_cmd:
                env, target, alias_args, wrappers = _parse_shell_command(alias_cmd, source=f"alias {raw}")
                inner = resolve_codex_spec(
                    target,
                    extra_args=(*alias_args, *extra_args),
                    lookup_alias=False,
                    _seen=seen,
                )
                merged_env = {**inner.env, **env}
                model, profile, cleaned = _extract_alias_metadata(list(inner.extra_args))
                codex_home = (
                    _expand_home(merged_env["CODEX_HOME"])
                    if merged_env.get("CODEX_HOME")
                    else inner.alias_codex_home
                )
                return CodexSpec(
                    selector=raw,
                    executable=inner.executable,
                    mount_dir=inner.mount_dir,
                    extra_args=tuple(cleaned),
                    env=merged_env,
                    source_kind="alias",
                    alias_model=model or inner.alias_model,
                    alias_profile=profile or inner.alias_profile,
                    alias_codex_home=codex_home,
                    host_wrappers=tuple(dict.fromkeys((*wrappers, *inner.host_wrappers))),
                )
        raise ValueError(
            f"codex executable or alias not found: {raw}. "
            "Pass --codex-bin /path/to/codex (and optionally --codex-home / --codex-args)."
        )

    real = resolved_path.resolve()
    if _is_codex_js(real):
        native = _resolve_npm_native_dir(real)
        if native is None:
            raise ValueError(
                f"codex npm wrapper {real} has no Linux musl native binary; "
                "reinstall @openai/codex or pass the native binary path"
            )
        vendor_dir, native_bin = native
        model, profile, cleaned = _extract_alias_metadata(list(extra_args))
        return CodexSpec(
            selector=raw,
            executable=native_bin,
            mount_dir=vendor_dir,
            extra_args=tuple(cleaned),
            source_kind="npm_native",
            alias_model=model,
            alias_profile=profile,
        )

    if _is_elf(real):
        model, profile, cleaned = _extract_alias_metadata(list(extra_args))
        return CodexSpec(
            selector=raw,
            executable=real,
            mount_dir=None,
            extra_args=tuple(cleaned),
            source_kind="binary",
            alias_model=model,
            alias_profile=profile,
        )

    wrapper = _parse_wrapper_script(real)
    if wrapper is not None:
        env, target, wrap_args, wrappers = wrapper
        inner = resolve_codex_spec(
            target,
            extra_args=(*wrap_args, *extra_args),
            lookup_alias=False,
            _seen=seen,
        )
        merged_env = {**inner.env, **env}
        model, profile, cleaned = _extract_alias_metadata(list(inner.extra_args))
        codex_home = (
            _expand_home(merged_env["CODEX_HOME"])
            if merged_env.get("CODEX_HOME")
            else inner.alias_codex_home
        )
        return CodexSpec(
            selector=raw,
            executable=inner.executable,
            mount_dir=inner.mount_dir,
            extra_args=tuple(cleaned),
            env=merged_env,
            source_kind="wrapper",
            alias_model=model or inner.alias_model,
            alias_profile=profile or inner.alias_profile,
            alias_codex_home=codex_home,
            host_wrappers=tuple(dict.fromkeys((*wrappers, *inner.host_wrappers))),
        )

    # Fallback: executable script/stub (for fake-CLI tests or custom launchers).
    model, profile, cleaned = _extract_alias_metadata(list(extra_args))
    return CodexSpec(
        selector=raw,
        executable=real,
        mount_dir=None,
        extra_args=tuple(cleaned),
        source_kind="binary",
        alias_model=model,
        alias_profile=profile,
    )


def parse_extra_args(raw: str | None) -> list[str]:
    if not raw or not str(raw).strip():
        return []
    try:
        return shlex.split(str(raw))
    except ValueError as exc:
        raise ValueError(f"invalid --codex-args quoting: {exc}") from exc


def describe_spec(spec: CodexSpec) -> dict:
    """Secret-free metadata suitable for recipe.json."""
    return {
        "selector": spec.selector,
        "source_kind": spec.source_kind,
        "binary_name": spec.executable.name,
        "uses_native_dir": spec.mount_dir is not None,
        "extra_args": list(spec.extra_args),
        "alias_model": spec.alias_model,
        "alias_profile": spec.alias_profile,
        "has_alias_codex_home": spec.alias_codex_home is not None,
        "host_wrappers": list(spec.host_wrappers),
    }


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def proxy_config_toml(*, port: int, model: str, wire_api: str = "responses") -> str:
    """Build an isolated Codex config.toml pointing at the host LLM proxy."""
    api = "responses" if wire_api in ("responses", "auto", "") else "chat"
    return "\n".join([
        'model_provider = "cfubench"',
        f"model = {_toml_str(model)}",
        'web_search = "disabled"',
        "",
        "[model_providers.cfubench]",
        'name = "CfuGym-Bench host proxy"',
        f"base_url = {_toml_str(f'http://127.0.0.1:{port}/v1')}",
        'env_key = "CFUBENCH_PROXY_TOKEN"',
        f"wire_api = {_toml_str(api)}",
        "",
    ])


def default_codex_home(spec: CodexSpec | None = None, explicit: Path | str | None = None) -> Path:
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    if spec is not None and spec.alias_codex_home is not None:
        return spec.alias_codex_home
    env_home = os.environ.get("CODEX_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".codex"


def _copy_private_file(source: Path, dest: Path) -> None:
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(dest, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(source.read_bytes())


def stage_host_login(
    home_dir: Path,
    *,
    source_codex_home: Path,
    profile: str | None = None,
    copy_config: bool = False,
) -> list[Path]:
    """Copy only allowlisted auth (and optional profile/config) into isolated home.

    Never copies sessions, history, AGENTS.md, memories or execpolicy rules.
    Returns paths that MUST be removed once the run finishes.
    """
    source_home = Path(source_codex_home).expanduser()
    auth_src = source_home / "auth.json"
    if not auth_src.is_file():
        raise ValueError(
            f"codex auth.json not found at {auth_src}; run `codex login` first "
            "or pass --codex-home <dir>"
        )
    dest_codex = Path(home_dir) / ".codex"
    dest_codex.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged: list[Path] = []
    auth_dst = dest_codex / "auth.json"
    _copy_private_file(auth_src, auth_dst)
    staged.append(auth_dst)

    if copy_config:
        cfg_src = source_home / "config.toml"
        if not cfg_src.is_file():
            raise ValueError(f"codex config.toml not found at {cfg_src}")
        cfg_dst = dest_codex / "config.toml"
        _copy_private_file(cfg_src, cfg_dst)
        staged.append(cfg_dst)

    if profile is not None:
        if not _PROFILE_NAME_RE.fullmatch(profile):
            raise ValueError(f"invalid codex profile name: {profile}")
        prof_src = source_home / f"{profile}.config.toml"
        if prof_src.is_file():
            prof_dst = dest_codex / f"{profile}.config.toml"
            _copy_private_file(prof_src, prof_dst)
            staged.append(prof_dst)
        elif not copy_config:
            # Codex also supports legacy `[profiles.<name>]` inside config.toml.
            cfg_src = source_home / "config.toml"
            if not cfg_src.is_file():
                raise ValueError(
                    f"codex profile {profile!r} not found under {source_home}"
                )
            cfg_dst = dest_codex / "config.toml"
            _copy_private_file(cfg_src, cfg_dst)
            staged.append(cfg_dst)
    return staged


def stage_proxy_config(home_dir: Path, config_toml: str) -> Path:
    dest_codex = Path(home_dir) / ".codex"
    dest_codex.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg_dst = dest_codex / "config.toml"
    fd = os.open(cfg_dst, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(config_toml)
    return cfg_dst


def cleanup_staged_credentials(paths: list[Path]) -> None:
    for path in paths:
        try:
            Path(path).unlink()
        except OSError:
            pass


def rollout_budget_config(limit_tokens: int) -> str:
    return (
        "features.rollout_budget={enabled=true,limit_tokens=%d,enforce_limit=true,"
        "reminder_at_context_start=false,reminder_at_remaining_tokens=[],"
        "sampling_token_weight=1.0,prefill_token_weight=1.0}"
    ) % int(limit_tokens)


def budget_config_args(
    *,
    rollout_budget_tokens: int | None = None,
    model_hook: bool = False,
) -> list[str]:
    argv: list[str] = []
    if rollout_budget_tokens is not None and rollout_budget_tokens > 0:
        argv += [
            "-c",
            rollout_budget_config(rollout_budget_tokens),
            "-c",
            "suppress_unstable_features_warning=true",
        ]
    if model_hook:
        command = f"/usr/bin/python3 {MODEL_HOOK_CONTAINER}"
        pre = (
            'hooks.PreModelRequest=[{hooks=[{type="command",'
            f'command="{command}",timeout=10}}]}}]'
        )
        post = (
            'hooks.PostModelRequest=[{hooks=[{type="command",'
            f'command="{command}",timeout=10}}]}}]'
        )
        post_tool = (
            'hooks.PostToolUse=[{hooks=[{type="command",'
            f'command="{command}",timeout=10}}]}}]'
        )
        argv += [
            "-c",
            pre,
            "-c",
            post,
            "-c",
            post_tool,
            "--dangerously-bypass-hook-trust",
        ]
    return argv


def install_budget_hook(
    home: Path,
    *,
    max_llm_calls: int,
    max_total_tokens: int,
    timeout_s: float = 0.0,
    start_epoch: float | None = None,
) -> Path:
    codex_dir = Path(home) / ".codex"
    codex_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    script_path = codex_dir / "cfubench_model_hook.py"
    script = (
        _MODEL_HOOK_SCRIPT
        .replace("__MAX_CALLS__", str(int(max_llm_calls)))
        .replace("__MAX_TOKENS__", str(int(max_total_tokens)))
        .replace("__TIMEOUT_S__", repr(float(timeout_s)))
        .replace("__START_EPOCH__", repr(float(start_epoch if start_epoch is not None
                                                  else time.time())))
    )
    script_path.write_text(script, encoding="utf-8")
    os.chmod(script_path, 0o700)
    log_path = codex_dir / "cfubench_model_requests.jsonl"
    log_path.write_bytes(b"")
    os.chmod(log_path, 0o600)
    return log_path


def inspect_events(path: Path, start: int, end: int | None) -> tuple[str | None, bool, bool]:
    """Return ``(first thread_id, error seen, oversized line)`` for Codex JSONL."""
    session_id = None
    error_seen = False
    oversized = False
    with Path(path).open("rb") as log:
        log.seek(start)
        while end is None or log.tell() < end:
            line = log.readline(4 * 1024 * 1024 + 1)
            if not line:
                break
            if len(line) > 4 * 1024 * 1024:
                oversized = True
                break
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict):
                continue
            if session_id is None:
                candidate = event.get("thread_id") or event.get("session_id")
                if isinstance(candidate, str) and _SESSION_ID_RE.fullmatch(candidate):
                    session_id = candidate
            etype = event.get("type")
            if etype in ("error", "turn.failed"):
                error_seen = True
    return session_id, error_seen, oversized


def web_tools_used(path: Path) -> list[str]:
    names: set[str] = set()
    try:
        with Path(path).open("rb") as log:
            for line in log:
                if len(line) > 4 * 1024 * 1024:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                item = event.get("item") if isinstance(event.get("item"), dict) else {}
                item_type = item.get("type")
                if isinstance(item_type, str) and item_type in ("web_search", "web_fetch"):
                    names.add(item_type)
    except OSError:
        return []
    return sorted(names)


class _ModelUsageLog:
    """Incremental parser for the PostModelRequest hook log."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.offset = 0
        self.partial = b""
        self.calls = 0
        self.input_tokens = 0
        self.cached_input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.errors = 0
        self.blocked_reason = ""

    def poll(self) -> dict:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    self.offset += len(chunk)
                    data = self.partial + chunk
                    lines = data.split(b"\n")
                    self.partial = lines.pop()
                    for raw in lines:
                        self._apply(raw)
        except OSError:
            pass
        return self.snapshot()

    def _apply(self, raw: bytes) -> None:
        if not raw or len(raw) > 4 * 1024 * 1024:
            return
        try:
            event = json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, UnicodeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("kind")
        if kind == "blocked":
            reason = event.get("reason")
            if isinstance(reason, str) and reason:
                self.blocked_reason = reason
            return
        if kind != "post":
            return
        self.calls += 1
        status = event.get("status")
        if status in ("failed", "cancelled"):
            self.errors += 1
        usage = event.get("token_usage")
        if not isinstance(usage, dict):
            return
        inp = usage.get("input_tokens")
        cached = usage.get("cached_input_tokens")
        outp = usage.get("output_tokens")
        total = usage.get("total_tokens")
        inp_val = inp if isinstance(inp, int) and not isinstance(inp, bool) and inp >= 0 else 0
        cached_val = (
            cached if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0 else 0
        )
        outp_val = (
            outp if isinstance(outp, int) and not isinstance(outp, bool) and outp >= 0 else 0
        )
        total_val = (
            total
            if isinstance(total, int) and not isinstance(total, bool) and total >= 0
            else inp_val + outp_val
        )
        self.input_tokens += inp_val
        self.cached_input_tokens += cached_val
        self.output_tokens += outp_val
        self.total_tokens += total_val

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "errors": self.errors,
            "budget_exhausted": bool(self.blocked_reason),
            "exhausted_reason": self.blocked_reason,
        }


def summarize_usage(path: Path, model_log: Path | None = None) -> dict:
    """Aggregate model usage from the hook log, falling back to CLI events."""
    if model_log is not None and Path(model_log).is_file():
        hooked = _ModelUsageLog(model_log).poll()
        if hooked["calls"] or hooked["budget_exhausted"]:
            return hooked
    calls = 0
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    errors = 0
    try:
        with Path(path).open("rb") as log:
            for line in log:
                if len(line) > 4 * 1024 * 1024:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                etype = event.get("type")
                if etype == "turn.completed":
                    usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
                    inp = usage.get("input_tokens")
                    cached = usage.get("cached_input_tokens")
                    outp = usage.get("output_tokens")
                    if isinstance(inp, int) and not isinstance(inp, bool) and inp >= 0:
                        input_tokens += inp
                    if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                        cached_input_tokens += cached
                    if isinstance(outp, int) and not isinstance(outp, bool) and outp >= 0:
                        output_tokens += outp
                    calls += 1
                elif etype in ("error", "turn.failed"):
                    errors += 1
    except OSError:
        pass
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "errors": errors,
        "budget_exhausted": False,
        "exhausted_reason": "",
    }


def _filter_resume_args(args: tuple[str, ...] | list[str]) -> list[str]:
    result: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in _RESUME_UNSUPPORTED_VALUE_FLAGS and idx + 1 < len(args):
            idx += 2
            continue
        if tok in _RESUME_UNSUPPORTED_FLAGS:
            idx += 1
            continue
        if any(tok.startswith(flag + "=") for flag in _RESUME_UNSUPPORTED_VALUE_FLAGS):
            idx += 1
            continue
        result.append(tok)
        idx += 1
    return result


def build_exec_args(
    *,
    model: str | None = None,
    profile: str | None = None,
    extra_args: tuple[str, ...] | list[str] = (),
    budget_args: tuple[str, ...] | list[str] = (),
    ignore_user_config: bool = True,
    ephemeral: bool = False,
    session_id: str | None = None,
) -> list[str]:
    """Build ``codex exec`` or ``codex exec resume`` CLI arguments (stdin prompt)."""
    if session_id is not None:
        argv = [
            "exec", "resume", session_id,
            "--json", "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
            "--web-search", "disabled",
            "--ignore-rules",
        ]
        if ignore_user_config:
            argv.append("--ignore-user-config")
        if ephemeral:
            argv.append("--ephemeral")
        if model:
            argv += ["--model", model]
        if profile:
            argv += ["--profile", profile]
        argv += _filter_resume_args(extra_args)
        argv += list(budget_args)
        argv.append("-")
        return argv
    argv = [
        "exec", "--json", "--skip-git-repo-check",
        "-C", "/work",
        "--dangerously-bypass-approvals-and-sandbox",
        "--web-search", "disabled",
        "--no-read-memories", "--ignore-rules",
    ]
    if ignore_user_config:
        argv.append("--ignore-user-config")
    if ephemeral:
        argv.append("--ephemeral")
    if model:
        argv += ["--model", model]
    if profile:
        argv += ["--profile", profile]
    argv += list(extra_args)
    argv += list(budget_args)
    argv.append("-")
    return argv


def _codex_exec_path(spec: CodexSpec) -> str:
    if spec.mount_dir is not None:
        return f"{CODEX_DIST_TARGET}/bin/codex"
    return CODEX_BIN_TARGET


def _codex_path_prefix(spec: CodexSpec) -> str:
    parts = []
    if spec.mount_dir is not None:
        parts.append(f"{CODEX_DIST_TARGET}/bin")
        parts.append(f"{CODEX_DIST_TARGET}/codex-path")
    return ":".join(parts)


def sandbox(
    work: Path,
    spec: CodexSpec,
    *,
    home: Path,
    network: bool = False,
    control_socket: Path | None = None,
    client_path: Path | None = None,
    platform_repo: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> list[str]:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise ValueError("bubblewrap (bwrap) is required for unsandboxed-free codex runs")
    home = Path(home)
    if not home.is_dir():
        raise ValueError("sandbox home directory does not exist")
    path_env = "/opt/cfubench:/usr/local/bin:/usr/bin:/bin"
    prefix = _codex_path_prefix(spec)
    if prefix:
        path_env = prefix + ":" + path_env
    argv = [
        bwrap, "--die-with-parent", "--new-session", "--unshare-all",
        "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--dir", "/home", "--bind", str(home.resolve()), "/home/agent",
        "--setenv", "HOME", "/home/agent",
        "--setenv", "CODEX_HOME", "/home/agent/.codex",
        "--setenv", "PATH", path_env,
    ]
    backend = opencode._task_cost_backend(Path(work).resolve().parent)
    if backend:
        argv += ["--setenv", "CFUBENCH_COST_BACKEND", backend]
    for key, value in (extra_env or {}).items():
        argv += ["--setenv", str(key), str(value)]
    for path in (
        "/usr", "/bin", "/lib", "/lib64", "/etc/ssl/certs", "/etc/hosts",
        "/etc/nsswitch.conf", "/etc/resolv.conf", "/etc/localtime",
    ):
        if Path(path).exists():
            argv += ["--ro-bind", path, path]
    if network:
        argv += ["--share-net"]
    if control_socket:
        source = Path(control_socket)
        if not source.is_socket():
            raise ValueError("control socket does not exist")
        if client_path is None or not Path(client_path).is_file():
            raise ValueError("bench client script is missing")
        argv += [
            "--dir", "/run/cfubench", "--dir", "/opt/cfubench",
            "--bind", str(source.resolve()), "/run/cfubench/control.sock",
            "--setenv", "CFUBENCH_CONTROL_SOCK", "/run/cfubench/control.sock",
            "--ro-bind", str(Path(client_path).resolve()), "/opt/cfubench/bench",
        ]
    if platform_repo:
        source = Path(platform_repo)
        if not source.is_dir():
            raise ValueError("platform snapshot is missing")
        argv += ["--dir", "/platform", "--ro-bind", str(source.resolve()), "/platform/repo"]
    if spec.mount_dir is not None:
        argv += ["--ro-bind", str(spec.mount_dir.resolve()), CODEX_DIST_TARGET]
    else:
        argv += ["--ro-bind", str(spec.executable.resolve()), CODEX_BIN_TARGET]
    argv += [
        "--bind", str(Path(work).resolve()), "/work",
        "--chdir", "/work",
        "--", _codex_exec_path(spec),
    ]
    return argv


def docker_sandbox(
    root: Path,
    spec: CodexSpec,
    *,
    image: str,
    container_name: str,
    network: bool = False,
    control_socket: Path | None = None,
    llm_socket: Path | None = None,
    proxy_token: str | None = None,
    egress_proxy_url: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> list[str]:
    docker = shutil.which("docker")
    if not docker:
        raise ValueError("Docker CLI is required for --image")
    if not image:
        raise ValueError("a solver image is required")
    root = Path(root).resolve()
    work = root / "work"
    scratch = root / "scratch"
    home = root / "home"
    for path in (scratch, home):
        path.mkdir(mode=0o700, exist_ok=True)
    path_env = "/opt/toolchains/bin:/opt/cfubench:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    prefix = _codex_path_prefix(spec)
    if prefix:
        path_env = prefix + ":" + path_env
    argv = [
        docker, "run", "-i", "--rm", "--name", container_name,
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", os.environ.get("CFUBENCH_DOCKER_PIDS", "1024"),
        "--memory", os.environ.get("CFUBENCH_DOCKER_MEMORY", "12g"),
        "--cpus", os.environ.get("CFUBENCH_DOCKER_CPUS", "8"),
        "--network", "host" if network else "none",
        "--tmpfs", "/tmp:rw,exec,size=1g",
        "--workdir", "/work",
        "--mount", f"type=bind,source={work},target=/work",
        "--mount", f"type=bind,source={scratch},target=/scratch",
        "--mount", f"type=bind,source={home},target=/home/agent",
        "--env", "LANG=C.UTF-8",
        "--env", "HOME=/home/agent",
        "--env", "CODEX_HOME=/home/agent/.codex",
        "--env", f"PATH={path_env}",
    ]
    backend = opencode._task_cost_backend(root)
    if backend:
        argv += ["--env", f"CFUBENCH_COST_BACKEND={backend}"]
    if spec.mount_dir is not None:
        argv += [
            "--mount",
            f"type=bind,source={spec.mount_dir.resolve()},target={CODEX_DIST_TARGET},readonly",
        ]
    else:
        argv += [
            "--mount",
            f"type=bind,source={spec.executable.resolve()},target={CODEX_BIN_TARGET},readonly",
        ]
    if proxy_token is not None:
        argv += ["--env", f"CFUBENCH_PROXY_TOKEN={proxy_token}"]
    if egress_proxy_url:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                    "http_proxy", "https_proxy", "all_proxy"):
            argv += ["--env", f"{key}={egress_proxy_url}"]
        for key in ("NO_PROXY", "no_proxy"):
            argv += ["--env", f"{key}=127.0.0.1,localhost"]
    for key, value in (extra_env or {}).items():
        if key == "CODEX_HOME":
            continue
        argv += ["--env", f"{key}={value}"]
    if control_socket:
        source = Path(control_socket)
        if not source.is_socket():
            raise ValueError("control socket does not exist")
        argv += [
            "--mount",
            f"type=bind,source={source.resolve()},target=/run/cfubench/control.sock",
            "--env", "CFUBENCH_CONTROL_SOCK=/run/cfubench/control.sock",
        ]
    if llm_socket is not None:
        source = Path(llm_socket)
        if not source.is_socket():
            raise ValueError("LLM proxy socket does not exist")
        argv += [
            "--mount",
            f"type=bind,source={source.resolve()},target=/run/cfubench/llm.sock",
        ]
    return argv + [image, _codex_exec_path(spec)]


def solve(
    root: Path,
    instruction: str,
    *,
    spec: CodexSpec,
    model: str | None = None,
    timeout: int | float | None,
    network: bool,
    auth_mode: str = "host_login",
    codex_home: Path | None = None,
    profile: str | None = None,
    copy_config: bool = False,
    proxy_config_text: str | None = None,
    proxy_token: str | None = None,
    control_socket: Path | None = None,
    client_path: Path | None = None,
    platform_repo: Path | None = None,
    image: str | None = None,
    deadline: float | None = None,
    llm_socket: Path | None = None,
    egress_proxy_url: str | None = None,
    network_mode: str | None = None,
    max_continuations: int = 0,
    max_llm_calls: int = 0,
    max_total_tokens: int = 0,
    stop_requested=None,
    check_ready=None,
    min_continuation_seconds: float = opencode.MIN_CONTINUATION_SECONDS,
) -> dict:
    """Run Codex CLI inside Docker or bwrap with optional continuation nudging."""
    if (isinstance(max_continuations, bool)
            or not isinstance(max_continuations, int)
            or max_continuations < 0):
        raise ValueError("max_continuations must be a non-negative integer")
    if (isinstance(min_continuation_seconds, bool)
            or not isinstance(min_continuation_seconds, (int, float))
            or min_continuation_seconds < 0):
        raise ValueError("min_continuation_seconds must be non-negative")
    for name, value in (("max_llm_calls", max_llm_calls),
                        ("max_total_tokens", max_total_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if auth_mode not in ("proxy", "host_login"):
        raise ValueError(f"unsupported codex auth_mode: {auth_mode}")
    docker_cli = bool(image)
    if llm_socket is not None and not docker_cli:
        raise ValueError("closed-network LLM proxy requires a Docker --image sandbox")
    if auth_mode == "host_login" and not network:
        if not (docker_cli and llm_socket is not None and egress_proxy_url):
            raise ValueError(
                "codex host-login mode requires either --image (Docker --network none with "
                "host egress allowlist proxy) or --allow-network (open track)"
            )
    resolved_network_mode = network_mode or ("host" if network else "none")
    effective_model = model or spec.alias_model
    effective_profile = profile or spec.alias_profile
    root = Path(root)
    home = root / "home"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged_files: list[Path] = []
    if auth_mode == "host_login":
        source_home = default_codex_home(spec, codex_home)
        staged_files = stage_host_login(
            home,
            source_codex_home=source_home,
            profile=effective_profile,
            copy_config=copy_config,
        )
        ignore_user_config = not (copy_config or effective_profile is not None)
    else:
        if not proxy_config_text or proxy_token is None:
            raise ValueError("codex proxy mode requires proxy_config_text and proxy_token")
        staged_files = [stage_proxy_config(home, proxy_config_text)]
        ignore_user_config = False
    budget_enabled = auth_mode == "host_login" and (
        max_llm_calls > 0 or max_total_tokens > 0
    )
    hook_timeout = (
        float(timeout)
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
        and timeout > 0 else 0.0
    )
    if deadline is not None:
        remaining = max(0.0, deadline - time.monotonic())
        hook_timeout = remaining if hook_timeout <= 0 else min(hook_timeout, remaining)
    hook_start_epoch = time.time()
    model_log_path = None
    model_usage_log = None
    if budget_enabled:
        model_log_path = install_budget_hook(
            home,
            max_llm_calls=max_llm_calls,
            max_total_tokens=max_total_tokens,
            timeout_s=hook_timeout,
            start_epoch=hook_start_epoch,
        )
        model_usage_log = _ModelUsageLog(model_log_path)

    def next_budget_args() -> list[str]:
        if not budget_enabled:
            return []
        rollout_tokens = None
        if max_total_tokens > 0 and model_usage_log is not None:
            snapshot = model_usage_log.poll()
            remaining_tokens = max(0, max_total_tokens - snapshot["total_tokens"])
            if remaining_tokens <= 0:
                return []
            rollout_tokens = remaining_tokens
        return budget_config_args(
            rollout_budget_tokens=rollout_tokens, model_hook=True
        )

    def make_base_argv():
        turn_container = None
        if docker_cli:
            turn_container = f"cfubench-{root.name}-{uuid4().hex[:8]}"
            command = docker_sandbox(
                root, spec, image=image, container_name=turn_container,
                network=network, control_socket=control_socket,
                llm_socket=llm_socket, proxy_token=proxy_token,
                egress_proxy_url=egress_proxy_url,
            )
        else:
            extra_env = {"CFUBENCH_PROXY_TOKEN": proxy_token} if proxy_token is not None else None
            command = sandbox(
                root / "work", spec, home=home, network=network,
                control_socket=control_socket, client_path=client_path,
                platform_repo=platform_repo, extra_env=extra_env,
            )
        return command, turn_container

    start = time.monotonic()
    if deadline is None:
        deadline = start + timeout if timeout is not None else None
    status = "agent_error"
    code = None
    session_id = None
    continuation_count = 0
    continuation_stop_reason = None
    budget_stop_reason = None

    try:
        with (root / "events.jsonl").open("xb") as output, (root / "stderr.log").open("xb") as err:
            env = opencode._docker_env() if docker_cli else {"LANG": "C.UTF-8"}
            events_path = root / "events.jsonl"

            def _stop_active(proc, turn_container):
                if turn_container:
                    opencode._docker_remove(turn_container)
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            proc.kill()
                        except OSError:
                            pass

            def _run_turn(argv, prompt_text, *, turn_timeout, turn_container):
                nonlocal budget_stop_reason
                turn_start_offset = events_path.stat().st_size
                turn_code = None
                turn_status = "agent_error"
                turn_sid = None
                try:
                    if turn_timeout is not None and turn_timeout <= 0:
                        return "timeout", None, None
                    if model_usage_log is None:
                        proc = subprocess.run(
                            argv,
                            input=prompt_text.encode("utf-8"),
                            stdout=output,
                            stderr=err,
                            timeout=turn_timeout,
                            env=env,
                        )
                        turn_code = proc.returncode
                        turn_status = "completed" if turn_code == 0 else "agent_error"
                    else:
                        proc = subprocess.Popen(
                            argv,
                            stdin=subprocess.PIPE,
                            stdout=output,
                            stderr=err,
                            env=env,
                            start_new_session=True,
                        )
                        try:
                            if proc.stdin is not None:
                                try:
                                    proc.stdin.write(prompt_text.encode("utf-8"))
                                    proc.stdin.close()
                                except (BrokenPipeError, OSError):
                                    pass
                            turn_deadline = (
                                None if turn_timeout is None
                                else time.monotonic() + turn_timeout
                            )
                            while proc.poll() is None:
                                if (turn_deadline is not None
                                        and time.monotonic() >= turn_deadline):
                                    turn_status = "timeout"
                                    break
                                snapshot = model_usage_log.poll()
                                if snapshot["budget_exhausted"]:
                                    budget_stop_reason = (
                                        snapshot["exhausted_reason"] or "budget_exhausted"
                                    )
                                    turn_status = "agent_error"
                                    break
                                time.sleep(0.05)
                            if proc.poll() is None:
                                _stop_active(proc, turn_container)
                            turn_code = proc.wait()
                            if turn_status != "timeout" and budget_stop_reason is None:
                                turn_status = "completed" if turn_code == 0 else "agent_error"
                        except BaseException:
                            if proc.poll() is None:
                                _stop_active(proc, turn_container)
                            raise
                except subprocess.TimeoutExpired:
                    turn_status = "timeout"
                finally:
                    if turn_container and turn_code is None:
                        opencode._docker_remove(turn_container)
                    output.flush()
                    err.flush()
                if turn_status == "completed":
                    sid, error_seen, oversized = inspect_events(events_path, turn_start_offset, None)
                    turn_sid = sid
                    if oversized:
                        turn_status = "oversized_event"
                    elif error_seen:
                        turn_status = "agent_error"
                elif turn_status != "timeout":
                    sid, _error_seen, _oversized = inspect_events(events_path, turn_start_offset, None)
                    turn_sid = sid
                return turn_status, turn_code, turn_sid

            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                status = "timeout"
            else:
                base_argv, turn_container = make_base_argv()
                argv = base_argv + build_exec_args(
                    model=effective_model,
                    profile=effective_profile,
                    extra_args=spec.extra_args,
                    budget_args=next_budget_args(),
                    ignore_user_config=ignore_user_config,
                    ephemeral=(max_continuations == 0),
                )
                status, code, first_sid = _run_turn(
                    argv, instruction,
                    turn_timeout=remaining if remaining is not None else timeout,
                    turn_container=turn_container,
                )
                if first_sid is not None:
                    session_id = first_sid

            if status == "completed" and max_continuations > 0 and control_socket is not None:
                while True:
                    if (root / "submission.json").exists():
                        continuation_stop_reason = "submitted"
                        break
                    if check_ready is not None:
                        ready, reason = check_ready()
                        if ready:
                            continuation_stop_reason = "workspace_valid"
                            break
                    else:
                        reason = "no submission.json was sealed via `bench submit`"
                    if continuation_count >= max_continuations:
                        continuation_stop_reason = "max_continuations"
                        break
                    if callable(stop_requested) and stop_requested():
                        continuation_stop_reason = "budget_exhausted"
                        break
                    if budget_enabled and model_usage_log is not None:
                        snapshot = model_usage_log.poll()
                        exhausted = snapshot["budget_exhausted"]
                        if max_llm_calls > 0 and snapshot["calls"] >= max_llm_calls:
                            exhausted = True
                        if max_total_tokens > 0 and snapshot["total_tokens"] >= max_total_tokens:
                            exhausted = True
                        if exhausted:
                            continuation_stop_reason = "budget_exhausted"
                            break
                    if not session_id:
                        continuation_stop_reason = "no_session_id"
                        break
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining < min_continuation_seconds:
                        continuation_stop_reason = "insufficient_time"
                        break
                    continuation_count += 1
                    cont_base, turn_container = make_base_argv()
                    cont_argv = cont_base + build_exec_args(
                        model=effective_model,
                        profile=effective_profile,
                        extra_args=spec.extra_args,
                        budget_args=next_budget_args(),
                        ignore_user_config=ignore_user_config,
                        session_id=session_id,
                    )
                    status, code, cont_sid = _run_turn(
                        cont_argv, opencode.format_stop_nudge(reason),
                        turn_timeout=remaining if remaining is not None else timeout,
                        turn_container=turn_container,
                    )
                    if cont_sid is not None:
                        session_id = cont_sid
                    if status != "completed":
                        continuation_stop_reason = "timeout" if status == "timeout" else "error"
                        break
    finally:
        cleanup_staged_credentials(staged_files)

    web_tools = web_tools_used(root / "events.jsonl")
    taint_reasons: list[str] = []
    if resolved_network_mode == "host":
        taint_reasons.append("open_network")
    if auth_mode == "host_login":
        taint_reasons.append("host_login")
    if web_tools:
        taint_reasons.append("web_tool_used")
    record = {
        "status": status,
        "exit_code": code,
        "elapsed_ms": round(1000 * (time.monotonic() - start)),
        "agent": "codex",
        "auth_mode": auth_mode,
        "network_mode": resolved_network_mode,
        "web_tools_used": web_tools,
        "taint_reasons": taint_reasons,
        "tainted": bool(taint_reasons),
        "continuation_count": continuation_count,
        "continuation_stop_reason": continuation_stop_reason,
    }
    if session_id is not None:
        record["session_id"] = session_id
    runs.publish(root / "agent.json", record)
    if auth_mode == "host_login" and not (root / "llm_usage.json").exists():
        usage = summarize_usage(root / "events.jsonl", model_log_path)
        if budget_enabled:
            if max_llm_calls > 0 and usage["calls"] >= max_llm_calls and not usage["budget_exhausted"]:
                usage["budget_exhausted"] = True
                usage["exhausted_reason"] = (
                    f"max_llm_calls reached ({usage['calls']}/{max_llm_calls})"
                )
            if (max_total_tokens > 0 and usage["total_tokens"] >= max_total_tokens
                    and not usage["budget_exhausted"]):
                usage["budget_exhausted"] = True
                usage["exhausted_reason"] = (
                    f"max_total_tokens reached ({usage['total_tokens']}/{max_total_tokens})"
                )
        runs.publish(root / "llm_usage.json", {
            "config": {
                "agent": "codex",
                "auth_mode": "host_login",
                "model": effective_model or "default",
                "selector": spec.selector,
                "source_kind": spec.source_kind,
            },
            "usage": usage,
            "usage_source": "model_request_hook" if budget_enabled else "cli_events",
            "budget": {
                "max_llm_calls": max_llm_calls,
                "max_total_tokens": max_total_tokens,
            },
            "network_mode": resolved_network_mode,
        })
    if status != "completed":
        raise ValueError(f"Codex {status}; inspect private logs in {root}")
    return record
