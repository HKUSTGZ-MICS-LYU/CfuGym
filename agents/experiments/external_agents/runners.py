"""Sandboxed CLI invocation builders for Codex CLI, Claude Code, and custom test agents."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

from . import sandbox as sandbox_mod


@dataclass(frozen=True)
class AgentInvocation:
    agent: str
    inner_cmd: list[str]
    sandbox_cmd: list[str]
    env: dict[str, str]
    stdin_file: str = ""
    home_dir: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _sandbox_home_root(layout: sandbox_mod.SandboxLayout, backend: str) -> str:
    return str(layout.agent_home) if backend == "local" else "/home/sandbox"


def _sandbox_workspace_root(layout: sandbox_mod.SandboxLayout, backend: str) -> str:
    return str(layout.workspace_dir) if backend == "local" else layout.container_workspace


def _sandbox_repo_root(layout: sandbox_mod.SandboxLayout, backend: str) -> str:
    return str(layout.repo_dir) if backend == "local" else layout.container_repo


def _base_env(
    layout: sandbox_mod.SandboxLayout,
    *,
    backend: str,
    proxy_port: int,
    conda_prefix: str | Path | None = None,
) -> dict[str, str]:
    home_root = _sandbox_home_root(layout, backend)
    path_parts: list[str] = []
    if backend == "local" and layout.bin_dir is not None:
        path_parts.append(str(layout.bin_dir))
    elif backend != "local":
        path_parts.append("/opt/cfugym/bin")
    if conda_prefix:
        path_parts.append(str(Path(conda_prefix).resolve() / "bin"))
    base_path = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    path_parts.append(base_path)
    return {
        "PATH": ":".join(part for part in path_parts if part),
        "HOME": home_root,
        "TMPDIR": str(layout.tmp_dir) if backend == "local" else "/tmp",
        "CFUGYM_PROXY_PORT": str(int(proxy_port)),
        "CFUGYM_SUBMIT_SOCK": str(layout.submit_sock) if backend == "local" else "/run/cfugym/submit.sock",
        "CFUGYM_LLM_SOCK": str(layout.llm_sock) if backend == "local" else "/run/cfugym/llm.sock",
        "SBT_OPTS": (
            f"-Dsbt.global.base={home_root}/.sbt/global "
            f"-Dsbt.boot.directory={home_root}/.sbt/boot "
            f"-Dsbt.ivy.home={home_root}/.ivy2 "
            "-Dsbt.offline=true -Dsbt.supershell=false"
        ),
    }


def _prepare_codex_env(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str,
    proxy_port: int,
    conda_prefix: str | Path | None,
) -> tuple[Path, dict[str, str]]:
    codex_home_host = layout.agent_home / "codex_home"
    codex_home_host.mkdir(parents=True, exist_ok=True)
    home_root = _sandbox_home_root(layout, backend)
    codex_home_sb = f"{home_root}/codex_home"
    model = str(llm_cfg.get("model") or "gpt-5")
    effort = str(llm_cfg.get("reasoning_effort") or "medium") if llm_cfg.get("thinking") else ""

    config_lines = [
        f"model = {_toml_quote(model)}",
        'model_provider = "cfugym_proxy"',
    ]
    if effort:
        config_lines.append(f"model_reasoning_effort = {_toml_quote(effort)}")
    config_lines.extend([
        "",
        "[model_providers.cfugym_proxy]",
        'name = "CfuGym Local Proxy"',
        f'base_url = "http://127.0.0.1:{int(proxy_port)}/v1"',
        'env_key = "CFUGYM_PROXY_KEY"',
        'wire_api = "responses"',
        "",
    ])
    (codex_home_host / "config.toml").write_text("\n".join(config_lines), encoding="utf-8")

    env = _base_env(layout, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix)
    env.update({
        "CODEX_HOME": codex_home_sb,
        "CFUGYM_PROXY_KEY": "cfugym-ephemeral",
        "OPENAI_API_KEY": "cfugym-ephemeral",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}/v1",
    })
    return codex_home_host, env


def _write_plan_prompts(layout: sandbox_mod.SandboxLayout, backend: str) -> tuple[str, str]:
    """Write Phase 1 (read-only plan) and Phase 2 (execute) prompts under agent_home."""
    home_root = _sandbox_home_root(layout, backend)
    sb_workspace = _sandbox_workspace_root(layout, backend)
    task_body = (
        layout.task_file.read_text(encoding="utf-8", errors="replace").strip()
        if layout.task_file.is_file()
        else f"Read `{sb_workspace}/TASK.md` for full task details."
    )
    plan_prompt = (
        f"{task_body}\n\n"
        "---\n"
        "## Phase 1: Read-Only Planning Turn\n"
        "Before editing any files, run this turn strictly in **read-only planning mode** (`workspace/` is mounted read-only "
        "and `cfu-submit` is disabled in this turn):\n"
        "1. Inspect the benchmark source, `workspace/baseline_profile.yaml`, `AgentCfu*.scala`, `sw/`, and any visible docs "
        "(`skills/cfu-designer/` if present in the repo).\n"
        "2. Do NOT attempt to edit files or run `cfu-submit` yet.\n"
        "3. Produce a concrete hardware/software CFU architecture & implementation plan covering:\n"
        "   - Hotspot bottleneck and acceleration strategy\n"
        "   - Custom instructions, `funct3`/`funct7` encodings, and operand/response semantics\n"
        "   - `cfu_config.yaml` datapath/memory parameters (e.g., `vlen`, whether TileLink load/store can be disabled)\n"
        "   - Software kernel integration, local self-test plan, and optimization strategy.\n"
    )
    exec_prompt = (
        "Your plan is approved (saved at `workspace/PLAN.md` if captured). "
        "You now have write access to `workspace/` and `cfu-submit` is enabled.\n"
        "Implement the CFU hardware and accelerated software according to your plan, test locally as needed, "
        "and run `cfu-submit` when ready for official validation.\n"
    )
    layout.agent_home.mkdir(parents=True, exist_ok=True)
    (layout.agent_home / "PLAN_PROMPT.md").write_text(plan_prompt, encoding="utf-8")
    (layout.agent_home / "EXEC_PROMPT.md").write_text(exec_prompt, encoding="utf-8")
    return f"{home_root}/PLAN_PROMPT.md", f"{home_root}/EXEC_PROMPT.md"


def build_codex_invocation(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str = "bwrap",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    docker_image: str = "ubuntu:22.04",
    codex_bin: str = "codex",
    extra_args: tuple[str, ...] = (),
) -> AgentInvocation:
    """Build an isolated Codex CLI invocation pointing to the local UDS proxy."""
    codex_home_host, env = _prepare_codex_env(
        layout, llm_cfg, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix
    )
    sb_repo = _sandbox_repo_root(layout, backend)
    sb_task = f"{_sandbox_workspace_root(layout, backend)}/TASK.md"

    inner_cmd = [
        codex_bin,
        "exec",
        "--json",
        "--ephemeral",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "-C",
        sb_repo,
        *extra_args,
        "-",
    ]
    sandbox_cmd = sandbox_mod.build_sandbox_command(
        layout,
        inner_cmd,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        stdin_file=sb_task,
        docker_image=docker_image,
        extra_env=env,
    )
    return AgentInvocation(
        agent="codex",
        inner_cmd=inner_cmd,
        sandbox_cmd=sandbox_cmd,
        env=env,
        stdin_file=sb_task,
        home_dir=codex_home_host,
        extra={"config_toml": str(codex_home_host / "config.toml")},
    )


def build_codex_plan_invocations(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str = "bwrap",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    docker_image: str = "ubuntu:22.04",
    codex_bin: str = "codex",
    extra_args: tuple[str, ...] = (),
) -> tuple[AgentInvocation, AgentInvocation]:
    """Build a 2-phase (read-only plan -> resumed execution) Codex CLI invocation pair."""
    codex_home_host, env = _prepare_codex_env(
        layout, llm_cfg, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix
    )
    home_root = _sandbox_home_root(layout, backend)
    sb_repo = _sandbox_repo_root(layout, backend)
    plan_stdin, exec_stdin = _write_plan_prompts(layout, backend)
    plan_out = f"{home_root}/PLAN.md"

    # Phase 1: omit --ephemeral so the session persists in isolated CODEX_HOME for resume.
    plan_inner = [
        codex_bin,
        "exec",
        "--json",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        "-C",
        sb_repo,
        "-o",
        plan_out,
        *extra_args,
        "-",
    ]
    plan_sandbox = sandbox_mod.build_sandbox_command(
        layout,
        plan_inner,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        stdin_file=plan_stdin,
        docker_image=docker_image,
        extra_env=env,
        workspace_readonly=True,
    )

    exec_inner = [
        codex_bin,
        "exec",
        "resume",
        "--last",
        "--all",
        "--json",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox",
        *extra_args,
        "-",
    ]
    exec_sandbox = sandbox_mod.build_sandbox_command(
        layout,
        exec_inner,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        stdin_file=exec_stdin,
        docker_image=docker_image,
        extra_env=env,
        workspace_readonly=False,
    )

    plan_inv = AgentInvocation(
        agent="codex",
        inner_cmd=plan_inner,
        sandbox_cmd=plan_sandbox,
        env=env,
        stdin_file=plan_stdin,
        home_dir=codex_home_host,
        extra={"phase": "plan", "config_toml": str(codex_home_host / "config.toml"), "plan_out": plan_out},
    )
    exec_inv = AgentInvocation(
        agent="codex",
        inner_cmd=exec_inner,
        sandbox_cmd=exec_sandbox,
        env=env,
        stdin_file=exec_stdin,
        home_dir=codex_home_host,
        extra={"phase": "execute", "config_toml": str(codex_home_host / "config.toml")},
    )
    return plan_inv, exec_inv


def _prepare_claude_env(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str,
    proxy_port: int,
    conda_prefix: str | Path | None,
) -> tuple[Path, dict[str, str]]:
    claude_home_host = layout.agent_home / "claude_home"
    claude_home_host.mkdir(parents=True, exist_ok=True)
    home_root = _sandbox_home_root(layout, backend)
    model = str(llm_cfg.get("model") or "claude-sonnet-4-5")

    env = _base_env(layout, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix)
    env.update({
        "HOME": f"{home_root}/claude_home",
        "XDG_CONFIG_HOME": f"{home_root}/claude_home/.config",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}",
        "ANTHROPIC_API_KEY": "cfugym-ephemeral",
        "ANTHROPIC_AUTH_TOKEN": "cfugym-ephemeral",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1",
    })
    return claude_home_host, env


def build_claude_invocation(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str = "bwrap",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    docker_image: str = "ubuntu:22.04",
    claude_bin: str = "claude",
    extra_args: tuple[str, ...] = (),
) -> AgentInvocation:
    """Build an isolated Claude Code invocation locked to a single model via local proxy."""
    claude_home_host, env = _prepare_claude_env(
        layout, llm_cfg, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix
    )
    sb_task = f"{_sandbox_workspace_root(layout, backend)}/TASK.md"

    prompt_text = (
        f"Read `{sb_task}` in the workspace and complete the CFU acceleration task. "
        "Submit your candidate via `cfu-submit` when ready."
    )
    inner_cmd = [
        claude_bin,
        "-p",
        prompt_text,
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
        "--disallowedTools",
        "WebSearch,WebFetch",
        *extra_args,
    ]
    sandbox_cmd = sandbox_mod.build_sandbox_command(
        layout,
        inner_cmd,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        docker_image=docker_image,
        extra_env=env,
    )
    return AgentInvocation(
        agent="claude",
        inner_cmd=inner_cmd,
        sandbox_cmd=sandbox_cmd,
        env=env,
        home_dir=claude_home_host,
    )


def build_claude_plan_invocations(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    backend: str = "bwrap",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    docker_image: str = "ubuntu:22.04",
    claude_bin: str = "claude",
    extra_args: tuple[str, ...] = (),
) -> tuple[AgentInvocation, AgentInvocation]:
    """Build a 2-phase (read-only `--permission-mode plan` -> `-c` execute) Claude Code pair."""
    claude_home_host, env = _prepare_claude_env(
        layout, llm_cfg, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix
    )
    sb_task = f"{_sandbox_workspace_root(layout, backend)}/TASK.md"
    plan_prompt = (
        f"Read `{sb_task}` in the workspace. This first turn is read-only planning: explore the codebase, "
        "baseline profile, and docs, do not edit files or run cfu-submit, and produce a detailed hardware/software CFU plan."
    )
    exec_prompt = (
        "Your plan is approved. You now have write access to `workspace/` and `cfu-submit` is enabled. "
        "Implement your planned CFU hardware and software, test locally as needed, and run `cfu-submit` when ready."
    )

    plan_inner = [
        claude_bin,
        "-p",
        plan_prompt,
        "--permission-mode",
        "plan",
        "--output-format",
        "stream-json",
        "--verbose",
        "--disallowedTools",
        "WebSearch,WebFetch",
        *extra_args,
    ]
    plan_sandbox = sandbox_mod.build_sandbox_command(
        layout,
        plan_inner,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        docker_image=docker_image,
        extra_env=env,
        workspace_readonly=True,
    )

    exec_inner = [
        claude_bin,
        "-c",
        "-p",
        exec_prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
        "--disallowedTools",
        "WebSearch,WebFetch",
        *extra_args,
    ]
    exec_sandbox = sandbox_mod.build_sandbox_command(
        layout,
        exec_inner,
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        docker_image=docker_image,
        extra_env=env,
        workspace_readonly=False,
    )

    return (
        AgentInvocation(
            agent="claude",
            inner_cmd=plan_inner,
            sandbox_cmd=plan_sandbox,
            env=env,
            home_dir=claude_home_host,
            extra={"phase": "plan"},
        ),
        AgentInvocation(
            agent="claude",
            inner_cmd=exec_inner,
            sandbox_cmd=exec_sandbox,
            env=env,
            home_dir=claude_home_host,
            extra={"phase": "execute"},
        ),
    )


def build_custom_invocation(
    layout: sandbox_mod.SandboxLayout,
    llm_cfg: dict[str, Any],
    *,
    command: list[str],
    backend: str = "local",
    cpus: int = 4,
    memory_gb: int = 16,
    conda_prefix: str | Path | None = None,
    proxy_port: int = 18080,
    docker_image: str = "ubuntu:22.04",
) -> AgentInvocation:
    """Build a custom/scripted agent invocation inside the exact same sandbox+bridge."""
    env = _base_env(layout, backend=backend, proxy_port=proxy_port, conda_prefix=conda_prefix)
    env.update({
        "OPENAI_API_KEY": "cfugym-ephemeral",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}/v1",
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}",
        "ANTHROPIC_API_KEY": "cfugym-ephemeral",
        "CFUGYM_TARGET_MODEL": str(llm_cfg.get("model") or ""),
        "CFUGYM_TASK_FILE": f"{_sandbox_workspace_root(layout, backend)}/TASK.md",
    })
    sandbox_cmd = sandbox_mod.build_sandbox_command(
        layout,
        list(command),
        backend=backend,
        cpus=cpus,
        memory_gb=memory_gb,
        conda_prefix=conda_prefix,
        proxy_port=proxy_port,
        docker_image=docker_image,
        extra_env=env,
    )
    return AgentInvocation(
        agent="custom",
        inner_cmd=list(command),
        sandbox_cmd=sandbox_cmd,
        env=env,
        home_dir=layout.agent_home,
    )


def run_sandboxed_agent(
    invocation: AgentInvocation,
    *,
    cwd: Path,
    transcript_path: Path,
    stderr_path: Path,
    max_wall_seconds: int = 3600,
    stop_events: tuple[tuple[str, threading.Event], ...] = (),
    backend: str = "bwrap",
    append: bool = False,
) -> dict[str, Any]:
    """Execute the sandboxed agent with wall-clock timeout and early-stop event watching."""
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    run_env = dict(os.environ)
    if backend == "local":
        run_env.update(invocation.env)

    t0 = time.monotonic()
    exit_reason = "normal"
    exit_code: int | None = None
    mode = "ab" if append else "wb"

    with transcript_path.open(mode) as out_f, stderr_path.open(mode) as err_f:
        proc = subprocess.Popen(
            invocation.sandbox_cmd,
            cwd=str(cwd),
            env=run_env,
            stdout=out_f,
            stderr=err_f,
            start_new_session=True,
        )
        try:
            deadline = t0 + max(1, int(max_wall_seconds))
            while True:
                ret = proc.poll()
                if ret is not None:
                    exit_code = int(ret)
                    break
                triggered = next((name for name, ev in stop_events if ev.is_set()), "")
                if triggered:
                    exit_reason = triggered
                    # Allow brief grace for the agent process to observe the final tool/HTTP result.
                    try:
                        exit_code = int(proc.wait(timeout=3.0))
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            exit_code = int(proc.wait(timeout=5.0))
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            exit_code = int(proc.wait())
                    break
                if time.monotonic() >= deadline:
                    exit_reason = "timeout"
                    proc.terminate()
                    try:
                        exit_code = int(proc.wait(timeout=5.0))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        exit_code = int(proc.wait())
                    break
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5.0)
                except OSError:
                    pass

    return {
        "exit_code": exit_code,
        "exit_reason": exit_reason,
        "timed_out": exit_reason == "timeout",
        "wall_seconds": round(time.monotonic() - t0, 2),
        "transcript_path": str(transcript_path),
        "stderr_path": str(stderr_path),
    }
