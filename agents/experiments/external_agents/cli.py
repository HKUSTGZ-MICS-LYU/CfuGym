"""CLI and matrix orchestrator for external coding agent experiments (Codex / Claude Code)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from typing import Any

from agents.cfu_design_agent.runtime import cost_budget, llm_config as llm_config_mod
from agents.experiments.harness import collection, naming, reporting

from . import llm_proxy, runners, sandbox as sandbox_mod, verify_broker


DEFAULT_CONDA_PREFIX = "/home/jzj/miniconda3/envs/mico_env"


@dataclass
class ExternalAgentConfig:
    agent: str
    llm_config: str
    benchmark: str
    run_id: str
    workdir: Path
    out_dir: str = "agents/generated"
    exp_id: str = ""
    repeat: int = 1
    visibility: str = "standard"
    hw_lang: str = "spinal"
    max_iters: int = 5
    max_submissions: int | None = None
    cost_backend: str = "yosys"
    fpga_part: str = "xc7a200tsbg484-1"
    target_frequency_mhz: float = 100.0
    validation_mode: str = "serial"
    max_yosys_cells: int = 100000
    eda_timeout: int = 3600
    vivado_threads: int = 4
    profile_cache: str = "on"
    ir_features: str = "off"
    loop: bool = False
    loop_rounds: int = 0
    loop_objective: str = "pareto"
    sandbox: str = "bwrap"
    cpus: int = 4
    memory_gb: int = 16
    conda_prefix: str = DEFAULT_CONDA_PREFIX
    sbt_target_cache: str = ""
    docker_image: str = "ubuntu:22.04"
    proxy_port: int = 18080
    max_total_tokens: int = 0
    max_cost_usd: float = 0.0
    max_llm_calls: int = 0
    max_wall_seconds: int = 3600
    input_per_1m_usd: float = 0.0
    cached_input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0
    custom_cmd: list[str] = field(default_factory=list)
    extra_agent_args: tuple[str, ...] = ()
    plan_first: bool = False
    keep_sandbox: bool = False
    sandbox_root: Path | None = None


def _build_plan_invocations(
    cfg: ExternalAgentConfig,
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
) -> tuple[runners.AgentInvocation, runners.AgentInvocation]:
    conda_prefix = cfg.conda_prefix if cfg.conda_prefix and Path(cfg.conda_prefix).is_dir() else None
    if cfg.agent == "codex":
        return runners.build_codex_plan_invocations(
            layout,
            llm_cfg,
            backend=cfg.sandbox,
            cpus=cfg.cpus,
            memory_gb=cfg.memory_gb,
            conda_prefix=conda_prefix,
            proxy_port=cfg.proxy_port,
            docker_image=cfg.docker_image,
            extra_args=cfg.extra_agent_args,
        )
    if cfg.agent == "claude":
        return runners.build_claude_plan_invocations(
            layout,
            llm_cfg,
            backend=cfg.sandbox,
            cpus=cfg.cpus,
            memory_gb=cfg.memory_gb,
            conda_prefix=conda_prefix,
            proxy_port=cfg.proxy_port,
            docker_image=cfg.docker_image,
            extra_args=cfg.extra_agent_args,
        )
    raise ValueError("--plan-first is supported for --agent codex and --agent claude")


def _build_invocation(
    cfg: ExternalAgentConfig,
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
) -> runners.AgentInvocation:
    conda_prefix = cfg.conda_prefix if cfg.conda_prefix and Path(cfg.conda_prefix).is_dir() else None
    if cfg.agent == "codex":
        return runners.build_codex_invocation(
            layout,
            llm_cfg,
            backend=cfg.sandbox,
            cpus=cfg.cpus,
            memory_gb=cfg.memory_gb,
            conda_prefix=conda_prefix,
            proxy_port=cfg.proxy_port,
            docker_image=cfg.docker_image,
            extra_args=cfg.extra_agent_args,
        )
    if cfg.agent == "claude":
        return runners.build_claude_invocation(
            layout,
            llm_cfg,
            backend=cfg.sandbox,
            cpus=cfg.cpus,
            memory_gb=cfg.memory_gb,
            conda_prefix=conda_prefix,
            proxy_port=cfg.proxy_port,
            docker_image=cfg.docker_image,
            extra_args=cfg.extra_agent_args,
        )
    if cfg.agent == "custom":
        if not cfg.custom_cmd:
            raise ValueError("--custom-cmd is required when --agent custom is selected")
        return runners.build_custom_invocation(
            layout,
            llm_cfg,
            command=cfg.custom_cmd,
            backend=cfg.sandbox,
            cpus=cfg.cpus,
            memory_gb=cfg.memory_gb,
            conda_prefix=conda_prefix,
            proxy_port=cfg.proxy_port,
            docker_image=cfg.docker_image,
        )
    raise ValueError(f"unsupported agent {cfg.agent!r}")


def _format_cli_summary(state: dict[str, Any]) -> str:
    """Render CfuGym-compatible stdout lines so harness.parsing/collection read them identically."""
    lines = [
        f"run_id={state.get('run_id', '')}",
        f"status={state.get('status', '')}",
        f"termination={state.get('termination_reason', '')}",
        f"stopped_at={state.get('stopped_at', '')}",
        f"report={state.get('final_report_path', '')}",
        f"visibility={state.get('visibility', '')}",
    ]
    hw_lang = str(state.get("hw_lang") or "spinal").strip().lower()
    if hw_lang != "spinal":
        lines.append(f"hw_lang={hw_lang}")
    gates = state.get("gates") or {}
    sim = gates.get("sim") or {}
    cost = gates.get("cost") or {}
    ref_c = sim.get("reference_cycles")
    cfu_c = sim.get("cfu_cycles")
    sp = sim.get("speedup_x100")
    lines.append("")
    lines.append("summary:")
    if ref_c and cfu_c and sp:
        lines.append(f"  cycles_before = {ref_c}")
        lines.append(f"  cycles_after  = {cfu_c}")
        lines.append(f"  speedup       = {int(sp) / 100.0:.2f}x")
    else:
        lines.append("  cycles_before = n/a")
        lines.append("  cycles_after  = n/a")
        lines.append("  speedup       = n/a")
    cost_metrics = cost.get("metrics") if isinstance(cost, dict) else None
    if isinstance(cost_metrics, dict) and cost_metrics.get("cells") is not None:
        lines.append(
            "  yosys_cost    = "
            f"top={cost_metrics.get('top', 'AgentCfu')} "
            f"cells={cost_metrics.get('cells', 0)} "
            f"wire_bits={cost_metrics.get('wire_bits', 0)} "
            f"memories={cost_metrics.get('memories', 0)} "
            f"memory_bits={cost_metrics.get('memory_bits', 0)}"
        )
    usage = state.get("request_usage") or {}
    if usage:
        lines.extend([
            "",
            "token_usage:",
            f"  calls       = {usage.get('calls', 0)}",
            f"  input_tokens= {usage.get('input_tokens') if usage.get('input_tokens') is not None else 0}",
            f"  output_tokens={usage.get('output_tokens') if usage.get('output_tokens') is not None else 0}",
            f"  total_tokens= {usage.get('total_tokens') if usage.get('total_tokens') is not None else 0}",
        ])
    return "\n".join(lines) + "\n"


def run_external_agent(cfg: ExternalAgentConfig) -> dict[str, Any]:
    """Run one full external-agent experiment (Host init -> Sandbox+Proxy+Broker -> Finalize)."""
    workdir = Path(cfg.workdir).resolve()
    started_at = datetime.now(timezone.utc).isoformat()
    max_subs = int(cfg.max_submissions) if cfg.max_submissions is not None else (
        int(cfg.max_iters) + (int(cfg.loop_rounds) if cfg.loop else 0)
    )
    max_subs = max(1, max_subs)

    state = verify_broker.init_host_run(
        workdir=workdir,
        run_id=cfg.run_id,
        benchmark=cfg.benchmark,
        llm_config_name=cfg.llm_config,
        external_agent=cfg.agent,
        out_dir=cfg.out_dir,
        visibility=cfg.visibility,
        hw_lang=cfg.hw_lang,
        max_iters=cfg.max_iters,
        max_submissions=max_subs,
        cost_backend=cfg.cost_backend,
        fpga_part=cfg.fpga_part,
        target_frequency_mhz=cfg.target_frequency_mhz,
        validation_mode=cfg.validation_mode,
        max_yosys_cells=cfg.max_yosys_cells,
        eda_timeout=cfg.eda_timeout,
        vivado_threads=cfg.vivado_threads,
        profile_cache=cfg.profile_cache,
        ir_features=cfg.ir_features,
        loop=cfg.loop,
        loop_objective=cfg.loop_objective,
        loop_rounds=cfg.loop_rounds,
    )

    host_run_dir = workdir / state["run_root"]
    sbt_cache = Path(cfg.sbt_target_cache).resolve() if cfg.sbt_target_cache else None
    layout = sandbox_mod.materialize_sandbox(
        workdir=workdir,
        run_id=cfg.run_id,
        host_run_root=state["run_root"],
        benchmark=cfg.benchmark,
        state=state,
        visibility=cfg.visibility,
        hw_lang=cfg.hw_lang,
        max_submissions=max_subs,
        loop=cfg.loop,
        loop_objective=cfg.loop_objective,
        cost_backend=cfg.cost_backend,
        fpga_part=cfg.fpga_part,
        target_frequency_mhz=cfg.target_frequency_mhz,
        max_yosys_cells=cfg.max_yosys_cells,
        sandbox_root=cfg.sandbox_root,
        sbt_target_cache=sbt_cache,
    )

    if cfg.sandbox == "local":
        mountpoint = layout.repo_dir / "workspace"
        if mountpoint.is_dir() and not mountpoint.is_symlink() and not any(mountpoint.iterdir()):
            mountpoint.rmdir()
            mountpoint.symlink_to(layout.workspace_dir)

    llm_cfg = llm_config_mod.effective_config(workdir, cfg.llm_config)
    if cfg.plan_first:
        plan_inv, exec_inv = _build_plan_invocations(cfg, layout, llm_cfg)
    else:
        invocation = _build_invocation(cfg, layout, llm_cfg)

    budget = llm_proxy.BudgetPolicy(
        max_total_tokens=int(cfg.max_total_tokens),
        max_cost_usd=float(cfg.max_cost_usd),
        max_llm_calls=int(cfg.max_llm_calls),
        input_per_1m_usd=float(cfg.input_per_1m_usd),
        cached_input_per_1m_usd=float(cfg.cached_input_per_1m_usd),
        output_per_1m_usd=float(cfg.output_per_1m_usd),
    )

    proxy = llm_proxy.LlmProxy.from_workdir(
        workdir,
        cfg.llm_config,
        host_run_dir=host_run_dir,
        budget=budget,
        listen_sock=layout.llm_sock,
    )
    broker = verify_broker.VerifyBroker(
        state=state,
        sandbox_layout=layout,
        listen_sock=layout.submit_sock,
        max_submissions=max_subs,
        loop=cfg.loop,
        loop_objective=cfg.loop_objective,
    )

    ext_dir = host_run_dir / "external_agent"
    ext_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = ext_dir / "transcript.jsonl"
    stderr_path = ext_dir / "stderr.log"

    run_meta: dict[str, Any] = {}
    try:
        with proxy, broker:
            cwd = layout.repo_dir if cfg.sandbox == "local" else workdir
            if cfg.plan_first:
                broker.allow_submit = False
                plan_meta = runners.run_sandboxed_agent(
                    plan_inv,
                    cwd=cwd,
                    transcript_path=transcript_path,
                    stderr_path=stderr_path,
                    max_wall_seconds=cfg.max_wall_seconds,
                    stop_events=(("budget_exhausted", proxy.exhausted_event),),
                    backend=cfg.sandbox,
                )
                plan_file = layout.agent_home / "PLAN.md"
                if plan_file.is_file():
                    shutil.copy2(plan_file, ext_dir / "plan.md")
                    shutil.copy2(plan_file, layout.workspace_dir / "PLAN.md")
                remaining_wall = max(0, int(cfg.max_wall_seconds - float(plan_meta.get("wall_seconds") or 0)))
                if (
                    plan_meta.get("exit_reason") == "normal"
                    and not proxy.exhausted_event.is_set()
                    and remaining_wall > 0
                ):
                    broker.allow_submit = True
                    exec_meta = runners.run_sandboxed_agent(
                        exec_inv,
                        cwd=cwd,
                        transcript_path=transcript_path,
                        stderr_path=stderr_path,
                        max_wall_seconds=remaining_wall,
                        stop_events=(
                            ("budget_exhausted", proxy.exhausted_event),
                            ("completed", broker.completed_event),
                        ),
                        backend=cfg.sandbox,
                        append=True,
                    )
                    run_meta = {
                        **exec_meta,
                        "wall_seconds": round(
                            float(plan_meta.get("wall_seconds") or 0) + float(exec_meta.get("wall_seconds") or 0), 2
                        ),
                        "plan_phase": plan_meta,
                    }
                else:
                    run_meta = {**plan_meta, "plan_phase": plan_meta}
            else:
                run_meta = runners.run_sandboxed_agent(
                    invocation,
                    cwd=cwd,
                    transcript_path=transcript_path,
                    stderr_path=stderr_path,
                    max_wall_seconds=cfg.max_wall_seconds,
                    stop_events=(
                        ("budget_exhausted", proxy.exhausted_event),
                        ("completed", broker.completed_event),
                    ),
                    backend=cfg.sandbox,
                )
        final_state = broker.finalize_host_run(exit_reason=str(run_meta.get("exit_reason") or ""))
    finally:
        if not cfg.keep_sandbox and cfg.sandbox_root is None and layout.root_dir.exists():
            shutil.rmtree(layout.root_dir, ignore_errors=True)

    finished_at = datetime.now(timezone.utc).isoformat()
    cli_stdout = _format_cli_summary(final_state)
    summary_info = {
        "state": final_state,
        "cli_stdout": cli_stdout,
        "run_meta": {
            **run_meta,
            "started_at": started_at,
            "finished_at": finished_at,
        },
        "proxy_usage": proxy.snapshot_usage(),
        "submissions": broker.submissions,
    }
    return summary_info


def _print_dry_run_plan(args: argparse.Namespace, workdir: Path) -> int:
    llm_cfg = llm_config_mod.effective_config(workdir, args.llm_config)
    benchmarks = [b.strip() for b in str(args.benchmarks).split(",") if b.strip()]
    max_subs = int(args.max_submissions) if args.max_submissions is not None else (
        int(args.max_iters) + (int(args.loop_rounds) if args.loop else 0)
    )
    max_subs = max(1, max_subs)

    with tempfile.TemporaryDirectory(prefix="cfugym_ext_dry_") as tmpdir:
        tmp_path = Path(tmpdir)
        layout = sandbox_mod.SandboxLayout(
            run_id=args.run_id or "dry-run-preview",
            root_dir=tmp_path,
            repo_dir=tmp_path / "repo",
            workspace_dir=tmp_path / "workspace",
            sockets_dir=tmp_path / "sockets",
            llm_sock=tmp_path / "sockets" / "llm.sock",
            submit_sock=tmp_path / "sockets" / "submit.sock",
            agent_home=tmp_path / "agent_home",
            tmp_dir=tmp_path / "tmp",
            task_file=tmp_path / "workspace" / "TASK.md",
            bin_dir=tmp_path / "bin",
        )
        for d in (layout.repo_dir, layout.workspace_dir, layout.sockets_dir, layout.agent_home, layout.tmp_dir, layout.bin_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg = ExternalAgentConfig(
            agent=args.agent,
            llm_config=args.llm_config,
            benchmark=benchmarks[0] if benchmarks else "crc32",
            run_id=layout.run_id,
            workdir=workdir,
            out_dir=args.out_dir,
            visibility=args.visibility,
            hw_lang=args.hw_lang,
            max_iters=args.max_iters,
            max_submissions=max_subs,
            cost_backend=args.cost_backend,
            fpga_part=args.fpga_part,
            target_frequency_mhz=args.target_frequency_mhz,
            validation_mode=args.validation_mode,
            max_yosys_cells=args.max_yosys_cells,
            loop=args.loop,
            loop_rounds=args.loop_rounds,
            loop_objective=args.loop_objective,
            sandbox=args.sandbox,
            cpus=args.cpus,
            memory_gb=args.memory_gb,
            conda_prefix=args.conda_prefix,
            sbt_target_cache=args.sbt_target_cache,
            docker_image=args.docker_image,
            proxy_port=args.proxy_port,
            max_total_tokens=args.max_total_tokens,
            max_cost_usd=args.max_cost_usd,
            max_llm_calls=args.max_llm_calls,
            max_wall_seconds=args.max_wall_seconds,
            custom_cmd=shlex.split(args.custom_cmd) if args.custom_cmd else [],
            plan_first=bool(args.plan_first),
        )
        plan = {
            "dry_run": True,
            "agent": args.agent,
            "plan_first": bool(args.plan_first),
            "llm_config": args.llm_config,
            "locked_model": llm_cfg.get("model"),
            "upstream_base_url": llm_cfg.get("base_url") or "(default)",
            "api_mode": llm_cfg.get("api_mode"),
            "benchmarks": benchmarks,
            "repeats": args.repeats,
            "visibility": args.visibility,
            "hw_lang": args.hw_lang,
            "max_submissions": max_subs,
            "cost_backend": args.cost_backend,
            "loop": args.loop,
            "loop_objective": args.loop_objective,
            "sandbox": args.sandbox,
            "budget": {
                "max_total_tokens": args.max_total_tokens,
                "max_cost_usd": args.max_cost_usd,
                "max_llm_calls": args.max_llm_calls,
                "max_wall_seconds": args.max_wall_seconds,
            },
        }
        if args.plan_first:
            plan_inv, exec_inv = _build_plan_invocations(cfg, layout, llm_cfg)
            plan["plan_inner_cmd"] = plan_inv.inner_cmd
            plan["plan_sandbox_cmd"] = plan_inv.sandbox_cmd
            plan["exec_inner_cmd"] = exec_inv.inner_cmd
            plan["exec_sandbox_cmd"] = exec_inv.sandbox_cmd
        else:
            invocation = _build_invocation(cfg, layout, llm_cfg)
            plan["inner_cmd"] = invocation.inner_cmd
            plan["sandbox_cmd"] = invocation.sandbox_cmd
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Codex / Claude Code against CfuGym's official gates.")
    parser.add_argument("--agent", choices=("codex", "claude", "custom"), required=True)
    parser.add_argument("--custom-cmd", default="", help="Command string for --agent custom.")
    parser.add_argument("--llm-config", default=os.environ.get("CFU_AGENT_LLM_CONFIG", "default"))
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--out-dir", default="agents/generated")
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--benchmarks", default="crc32", help="Comma-separated Embench benchmark names.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--visibility", choices=("basic", "standard", "extended"), default="standard")
    parser.add_argument("--hw-lang", choices=("spinal", "verilog", "amaranth"), default="spinal")
    parser.add_argument("--max-iters", type=int, default=5)
    parser.add_argument("--max-submissions", type=int, default=None)
    parser.add_argument("--cost-backend", choices=("yosys", "vivado"), default="yosys")
    parser.add_argument("--fpga-part", default="xc7a200tsbg484-1")
    parser.add_argument("--target-frequency-mhz", type=float, default=100.0)
    parser.add_argument("--validation-mode", choices=("serial", "parallel"), default="serial")
    parser.add_argument("--max-yosys-cells", type=int, default=cost_budget.DEFAULT_MAX_CELLS)
    parser.add_argument("--eda-timeout", type=int, default=3600)
    parser.add_argument("--vivado-threads", type=int, default=4)
    parser.add_argument("--profile-cache", choices=("on", "off", "refresh"), default="on")
    parser.add_argument("--ir-features", choices=("off", "auto", "require", "approx"), default="off")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--loop-rounds", type=int, default=3)
    parser.add_argument("--loop-objective", choices=("performance", "pareto"), default="pareto")
    parser.add_argument("--sandbox", choices=("bwrap", "docker", "local"), default="bwrap")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory-gb", type=int, default=16)
    parser.add_argument("--conda-prefix", default=DEFAULT_CONDA_PREFIX)
    parser.add_argument("--sbt-target-cache", default="")
    parser.add_argument("--docker-image", default="ubuntu:22.04")
    parser.add_argument("--proxy-port", type=int, default=18080)
    parser.add_argument("--max-total-tokens", type=int, default=0)
    parser.add_argument("--max-cost-usd", type=float, default=0.0)
    parser.add_argument("--max-llm-calls", type=int, default=0)
    parser.add_argument("--max-wall-seconds", type=int, default=3600)
    parser.add_argument("--input-per-1m-usd", type=float, default=0.0)
    parser.add_argument("--cached-input-per-1m-usd", type=float, default=0.0)
    parser.add_argument("--output-per-1m-usd", type=float, default=0.0)
    parser.add_argument("--keep-sandbox", action="store_true")
    parser.add_argument(
        "--plan-first",
        action="store_true",
        help="Run a dedicated read-only planning turn before allowing workspace edits and cfu-submit (codex/claude).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workdir = Path(args.workdir).resolve()

    if args.dry_run:
        return _print_dry_run_plan(args, workdir)

    benchmarks = [b.strip() for b in str(args.benchmarks).split(",") if b.strip()]
    if not benchmarks:
        raise SystemExit("--benchmarks must name at least one benchmark")

    exp_id = args.exp_id or f"ext-{args.agent}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    exp_dir = workdir / args.out_dir / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    all_ok = True
    # Interleave by repeat wave so temporal drift affects all benchmarks uniformly.
    for repeat in range(1, max(1, int(args.repeats)) + 1):
        for bench in benchmarks:
            if args.run_id and len(benchmarks) == 1 and int(args.repeats) == 1:
                run_name = args.run_id
            else:
                model_label = f"{args.agent}-{args.llm_config}"
                run_name = naming.make_run_name(
                    exp_id,
                    model_label,
                    bench,
                    repeat,
                    args.max_iters,
                    hw_lang=args.hw_lang if args.hw_lang != "spinal" else "",
                )
            cfg = ExternalAgentConfig(
                agent=args.agent,
                llm_config=args.llm_config,
                benchmark=bench,
                run_id=run_name,
                workdir=workdir,
                out_dir=args.out_dir,
                exp_id=exp_id,
                repeat=repeat,
                visibility=args.visibility,
                hw_lang=args.hw_lang,
                max_iters=args.max_iters,
                max_submissions=args.max_submissions,
                cost_backend=args.cost_backend,
                fpga_part=args.fpga_part,
                target_frequency_mhz=args.target_frequency_mhz,
                validation_mode=args.validation_mode,
                max_yosys_cells=args.max_yosys_cells,
                eda_timeout=args.eda_timeout,
                vivado_threads=args.vivado_threads,
                profile_cache=args.profile_cache,
                ir_features=args.ir_features,
                loop=args.loop,
                loop_rounds=args.loop_rounds,
                loop_objective=args.loop_objective,
                sandbox=args.sandbox,
                cpus=args.cpus,
                memory_gb=args.memory_gb,
                conda_prefix=args.conda_prefix,
                sbt_target_cache=args.sbt_target_cache,
                docker_image=args.docker_image,
                proxy_port=args.proxy_port,
                max_total_tokens=args.max_total_tokens,
                max_cost_usd=args.max_cost_usd,
                max_llm_calls=args.max_llm_calls,
                max_wall_seconds=args.max_wall_seconds,
                input_per_1m_usd=args.input_per_1m_usd,
                cached_input_per_1m_usd=args.cached_input_per_1m_usd,
                output_per_1m_usd=args.output_per_1m_usd,
                custom_cmd=shlex.split(args.custom_cmd) if args.custom_cmd else [],
                plan_first=bool(args.plan_first),
                keep_sandbox=args.keep_sandbox,
            )
            outcome = run_external_agent(cfg)
            print(outcome["cli_stdout"], end="")

            run_dir = exp_dir / "runs" / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "stdout.log").write_text(outcome["cli_stdout"], encoding="utf-8")
            ext_err = workdir / args.out_dir / "runs" / run_name / "external_agent" / "stderr.log"
            if ext_err.is_file():
                shutil.copy2(ext_err, run_dir / "stderr.log")
            meta = {
                **outcome["run_meta"],
                "agent": args.agent,
                "visibility": args.visibility,
                "hw_lang": args.hw_lang,
            }
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            ablation_flags = (
                "--no-isa-contract",
                "--no-conformance",
                *(("--no-llvm-ir",) if args.ir_features == "off" else ()),
            )
            job = {
                "model": f"{args.agent}:{args.llm_config}",
                "benchmark": bench,
                "repeat": repeat,
                "layer": f"ext-{args.agent}",
                "ablation_flags": ablation_flags,
                "hw_lang": args.hw_lang,
                "visibility": args.visibility,
            }
            framework_run_dir = workdir / args.out_dir / "runs" / run_name
            record = collection.collect_record(exp_id, job, run_name, run_dir, framework_run_dir, meta=meta)
            collection.save_record(record, run_dir)
            if record.get("status") != "complete":
                all_ok = False

    exp_meta = {
        "exp_id": exp_id,
        "agent": args.agent,
        "llm_config": args.llm_config,
        "benchmarks": benchmarks,
        "repeats": args.repeats,
        "max_iters": args.max_iters,
        "visibility": args.visibility,
        "hw_lang": args.hw_lang,
        "cost_backend": args.cost_backend,
        "plan_first": bool(args.plan_first),
        "layers": {
            f"ext-{args.agent}": {
                "adds": f"External {args.agent} freeform agent",
                "visibility": args.visibility,
                "conformance_mode": "off",
                "conformance_promote": False,
                "max_conformance_runs": 0,
                "flags": (
                    "--no-isa-contract",
                    "--no-conformance",
                    *(("--no-llvm-ir",) if args.ir_features == "off" else ()),
                ),
            }
        },
    }
    reporting.aggregate(exp_dir, exp_meta)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
