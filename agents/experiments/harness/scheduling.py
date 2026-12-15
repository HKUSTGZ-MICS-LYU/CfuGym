"""Matrix expansion and scheduling: which runs exist and in which order they execute."""

from __future__ import annotations

import random

from agents.experiments.harness import naming
# The ``layers`` parameter of ``expand_matrix`` shadows the module name, so the
# vocabulary module is imported under an alias.
from agents.experiments.harness import layers as layer_vocab


def expand_matrix(models, benchmarks, repeats: int, layers=None, hw_langs=None) -> list[dict]:
    """One entry per run (cell x repeat), repeat-major order before scheduling.

    A cell is (layer, model, benchmark) and, when ``hw_langs`` is given, also the
    hardware language; ``layers`` defaults to the single un-ablated ``full``
    layer so the classic pass@k matrix is unchanged.  ``hw_langs`` defaults to
    ``None``: no language dimension is scheduled, jobs carry no ``hw_lang`` key
    and every run keeps its canonical name.
    """
    layer_names = list(layers) if layers else list(layer_vocab.DEFAULT_LAYERS)
    langs = _normalize_langs(hw_langs)
    jobs = []
    for repeat in range(1, int(repeats) + 1):
        for model in models:
            for benchmark in benchmarks:
                for layer in layer_names:
                    base = {
                        "model": model,
                        "benchmark": benchmark,
                        "repeat": repeat,
                        "infra_retry": 0,
                        "layer": layer,
                        "ablation_flags": layer_vocab.layer_flags(layer),
                        **({"visibility": layer_vocab.layer_visibility(layer),
                            "conformance_mode": layer_vocab.ABLATION_LAYERS[layer]["conformance_mode"],
                            "conformance_promote": False,
                            "max_conformance_runs": 2}
                           if layer_vocab.fixed_scheme((layer,)) else {}),
                    }
                    if not langs:
                        jobs.append(base)
                        continue
                    # Languages are the innermost axis so the arms of one
                    # model x benchmark land next to each other in an ordered
                    # schedule instead of one language sweeping a whole repeat.
                    for lang in langs:
                        jobs.append({**base, "hw_lang": lang})
    return jobs


def _normalize_langs(hw_langs) -> list[str]:
    """Scheduled languages in the given order, duplicates removed.

    An unknown name is a programming/CLI error, never a silently dropped arm:
    a typo must not quietly turn a three-arm comparison into two.
    """
    if hw_langs is None:
        return []
    langs: list[str] = []
    for value in hw_langs:
        lang = naming.normalize_hw_lang(value)
        if not lang:
            raise ValueError(
                f"unknown hardware language {value!r}; expected one of {', '.join(naming.HW_LANGS)}")
        if lang not in langs:
            langs.append(lang)
    return langs


def schedule_jobs(jobs: list[dict], seed: int) -> list[dict]:
    """Round-robin over repeats with a seeded shuffle of the cells each round.

    Replicates of the same cell land in different time slots, so gateway load or
    time-of-day drift is spread over all cells instead of concentrating on one.
    """
    rng = random.Random(seed)
    by_repeat: dict[int, list[dict]] = {}
    for job in jobs:
        by_repeat.setdefault(int(job["repeat"]), []).append(dict(job))
    ordered: list[dict] = []
    for repeat in sorted(by_repeat):
        round_jobs = by_repeat[repeat]
        rng.shuffle(round_jobs)
        if round_jobs and all(job.get('layer') in layer_vocab.ISA_PAIR for job in round_jobs):
            # Keep both arms close in dispatch time, alternating which goes first.
            pairs = {}
            for job in round_jobs:
                key = (job['model'], job['benchmark'], job.get('hw_lang'))
                pairs.setdefault(key, []).append(job)
            for index, pair in enumerate(pairs.values()):
                ordered.extend(sorted(pair, key=lambda j: j['layer'], reverse=(index + repeat) % 2 == 0))
        else:
            ordered.extend(round_jobs)
    return ordered


def filter_jobs(jobs: list[dict], only: list[str]) -> list[dict]:
    """Keep jobs whose run name contains every ``--only`` substring."""
    if not only:
        return list(jobs)
    tokens = [t.strip().lower() for t in only if t.strip()]
    kept = []
    for job in jobs:
        name = naming.job_run_name(
            job, job["exp_id"], job["max_iters"], job.get("infra_retry", 0)
        ).lower()
        if all(token in name for token in tokens):
            kept.append(job)
    return kept
