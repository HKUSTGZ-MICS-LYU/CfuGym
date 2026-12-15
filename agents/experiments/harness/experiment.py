"""Experiment metadata: ``experiment.yaml`` materialization and (re)loading."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from agents.cfu_design_agent.runtime import isolated_sim
from agents.experiments.harness import execution, layers, metrics


def check_sim_resume(prior: dict) -> None:
    # Pre-isolation schedules have no protocol field and use the legacy runner.
    if prior and prior.get('sim_protocol') != isolated_sim.protocol():
        raise SystemExit('simulation protocol mismatch: restore the original CFU_ISOLATED_SIM, '
                         'CFU_SIM_SLOTS and CFU_SIM_WALL_SECONDS settings or use a new --exp-id')


def materialize_experiment(opts) -> dict:
    scheme = layers.fixed_scheme(opts.layers)
    extra_flags = [arg for arg in getattr(opts, "agent_args", ()) if arg in layers.ABLATION_FLAG_NAMES]
    definitions = {}
    for name in opts.layers:
        entry = layers.ABLATION_LAYERS[name]
        definitions[name] = {
            "flags": list(layers.effective_ablation_flags((*layers.layer_flags(name), *extra_flags))),
            "adds": entry["adds"],
            "visibility": layers.layer_visibility(name, opts.visibility),
        }
        if scheme:
            definitions[name].update(
                conformance_mode=entry["conformance_mode"],
                conformance_promote=False,
                max_conformance_runs=getattr(opts, "max_conformance_runs", 2),
            )
    templates = {
        name: execution.build_argv(
            opts.python, opts.conda_env, None, "<config>", "<benchmark>", "<run_name>",
            opts.max_iters, entry["visibility"], opts.profile_cache,
            layers.job_run_flags({**entry, "ablation_flags": entry["flags"]}),
            [arg for arg in getattr(opts, "agent_args", ()) if arg not in layers.ABLATION_FLAG_NAMES],
        )
        for name, entry in definitions.items()
    }
    hw_langs = [str(item) for item in (getattr(opts, "hw_langs", ()) or [])]
    lang_templates = {
        lang: execution.build_argv(
            opts.python, opts.conda_env, None, "<config>", "<benchmark>", "<run_name>",
            opts.max_iters, opts.visibility, opts.profile_cache,
            (),
            [arg for arg in getattr(opts, "agent_args", ()) if arg not in layers.ABLATION_FLAG_NAMES],
            lang,
        )
        for lang in hw_langs
    }
    meta = {
        "sim_protocol": isolated_sim.protocol(),
        "ablation_scheme": scheme or "full-flow-v1",
        "exp_id": opts.exp_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "estimand": metrics.ESTIMAND_HELP,
        "models": opts.models,
        "benchmarks": opts.benchmarks,
        "repeats": opts.repeats,
        # Empty list means "no language dimension was scheduled": every run used
        # the agent default and keeps its canonical run name.
        "hw_langs": hw_langs,
        "max_iters": opts.max_iters,
        "attempt_budget": opts.max_iters,
        "temperature": opts.temperature,
        "conda_env": opts.conda_env,
        "python": opts.python,
        "visibility": "per-layer" if scheme else opts.visibility,
        "profile_cache": opts.profile_cache,
        "jobs": opts.jobs,
        "timeout": opts.timeout,
        "stop_on_deadline": getattr(opts, "stop_on_deadline", False),
        "seed": opts.seed,
        "infra_retries": opts.infra_retries,
        "infra_backoff": opts.infra_backoff,
        "rate_limit_backoff": opts.rate_limit_backoff,
        "sbt_lock": {
            "enabled": opts.sbt_lock,
            "file": str(opts.sbt_lock_file),
            "timeout": opts.sbt_lock_timeout,
        },
        "argv_template": templates[opts.layers[0]],
        "argv_templates_by_layer": templates,
        **({"argv_templates_by_hw_lang": lang_templates} if lang_templates else {}),
        "agent_args": list(getattr(opts, "agent_args", ()) or ()),
        "layers": definitions,
    }
    meta.update(execution.git_info(opts.workdir))
    return meta


def write_experiment_yaml(path: Path, meta: dict) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))


def read_experiment_yaml(path: Path) -> dict:
    """Load an experiment's ``experiment.yaml`` meta; a missing file gives ``{}``."""
    if not path.exists():
        return {}
    import yaml

    return yaml.safe_load(path.read_text()) or {}
