"""RunConfig: The run's inputs: what to do, how far, with which permissions."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from .schemas import AgentMode, HardwareLanguage, InputKind, Visibility


class RunConfig(TypedDict, total=False):
    """The run's inputs: what to do, how far, with which permissions."""

    task: str
    input_kind: InputKind
    input_mode: Literal["natural_language", "formatted_spec", "c_project", "embench"]
    workload_spec_path: str
    benchmark_name: str
    observation_plan: dict[str, Any]
    project_root: str
    kernel_file: str
    kernel_function: str
    build_cmd: str
    run_cmd: str
    test_cmd: str
    workdir: str
    out_dir: str
    model: str
    llm_config: str
    mode: AgentMode
    dry_run: bool
    apply_patch: bool
    run_commands: bool
    agent_tools: bool
    max_tool_rounds: int
    max_tool_calls: int
    max_tool_retries: int
    profile_cache: str
    ir_features: str
    stream_llm: bool
    max_output_tokens: int
    loop_optimize: bool
    stop_at_first_accept: bool
    loop_policy: str
    loop_objective: Literal["performance", "cost", "balanced", "pareto"]
    loop_parent: Literal["incumbent", "current"]
    loop_patience: int
    max_evals: int
    visibility: Visibility
    hw_lang: HardwareLanguage
    skip_sim: bool
    skip_yosys: bool
    skip_cost: bool
    cost_backend: Literal["yosys", "vivado"]
    max_yosys_cells: int
    fpga_part: str
    target_frequency_mhz: float
    eda_timeout: int
    vivado_threads: int
    validation_mode: Literal["parallel", "serial"]
    flow_version: int
    resume_eda_options: dict[str, Any]
    # Ablation switches (all default True; the --no-* CLI flags set False).
    llvm_ir: bool
    require_conformance: bool
    #: How the conformance capability is delivered:
    #: ``dev`` (agent-authored tests, evidence only), ``gate`` (the legacy
    #: host-rendered YAML-oracle rung) or ``off`` (ablation).
    conformance_mode: Literal["dev", "gate", "off"]
    #: Bounded number of ``run_conformance`` invocations per implementation stage.
    max_conformance_runs: int
    #: Promote a passing dev test to the ``hw_conformance`` gate (off by default:
    #: a dev test is evidence, and the ``sim`` rung owns the verdict).
    conformance_promote: bool
    isa_contract: bool
    max_iters: int
    max_answer_repairs: int
    max_preverify_repairs: int
    run_id: str
    run_root: str
    agent_cfu: bool
    thread_id: str
