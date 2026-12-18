"""Host-only, original-style LLM configuration for the OpenCode proxy.

The JSON file uses the same fields as ``agents/llm_configs/*.json``. The key is
resolved on the host and is never written into a run, recipe, log or sandbox.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from agents.cfu_design_agent.runtime import llm_config as legacy


LLM_RELAY_PORT = 18080


def load_config(workdir: Path, selector: str) -> dict:
    """Load a named config from agents/llm_configs or an explicit JSON file."""
    text = str(selector or "").strip()
    if not text:
        raise ValueError("--llm-config requires a config name or JSON path")
    path = Path(text).expanduser()
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError("an LLM config file must use the .json suffix")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read LLM config {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("LLM config must be a JSON object")
        try:
            return legacy.resolve_config(path.stem, data)
        except legacy.LlmConfigError as exc:
            raise ValueError(str(exc)) from exc
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", text):
        raise ValueError("--llm-config must be a config name or an existing .json file")
    try:
        return legacy.effective_config(Path(workdir), text)
    except legacy.LlmConfigError as exc:
        raise ValueError(str(exc)) from exc


def describe(cfg: dict, selector: str) -> dict:
    """Secret-free metadata suitable for recipe and result records."""
    try:
        parsed = urlsplit(str(cfg.get("base_url") or ""))
        host = parsed.hostname or ""
        endpoint = f"{parsed.scheme}://{host}" + (f":{parsed.port}" if parsed.port else "")
        if not host:
            endpoint = ""
    except ValueError:
        endpoint = ""
    raw_selector = str(selector)
    name = Path(raw_selector).stem if raw_selector.lower().endswith(".json") else raw_selector
    return {
        "config": name,
        "model": str(cfg.get("model") or ""),
        "api_mode": str(cfg.get("api_mode") or "auto"),
        "endpoint": endpoint,
        "api_key_configured": bool(cfg.get("api_key")),
        "thinking": bool(cfg.get("thinking")),
        "reasoning_effort": cfg.get("reasoning_effort") if cfg.get("thinking") else None,
        "output_reserve_tokens": cfg.get("output_reserve_tokens"),
    }


def opencode_config(*, port: int, model: str, token: str) -> dict:
    """Solver-visible provider config; contains no upstream credential."""
    return {
        "enabled_providers": ["cfubench"],
        "permission": {
            "webfetch": "deny",
            "websearch": "deny",
        },
        "provider": {
            "cfubench": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "CfuGym-Bench host proxy",
                "options": {
                    "baseURL": f"http://127.0.0.1:{port}/v1",
                    "apiKey": token,
                },
                "models": {"target": {"name": model}},
            }
        },
    }
