"""Local UDS/HTTP LLM proxy with model locking, protocol translation, RequestAudit, and budget kill-switch."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import socketserver
import ssl
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse
import uuid

from agents.cfu_design_agent.runtime import llm_config as llm_config_mod
from agents.cfu_design_agent.runtime.request_audit import RequestAudit


_FORBIDDEN_AUDIT_KEYS = frozenset({
    "api_key", "apikey", "authorization", "proxy_authorization",
    "headers", "http_headers", "default_headers", "extra_headers",
    "http_client", "async_http_client", "http_options", "httpx_client",
    "access_token", "bearer_token", "password", "client_secret", "cookies",
})


def _sanitize_for_audit(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, child in value.items():
            key_str = str(key)
            if key_str.lower().replace("-", "_") in _FORBIDDEN_AUDIT_KEYS:
                continue
            cleaned[key_str] = _sanitize_for_audit(child)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_for_audit(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_for_audit(item) for item in value]
    return value


@dataclass
class BudgetPolicy:
    max_total_tokens: int = 0
    max_cost_usd: float = 0.0
    max_llm_calls: int = 0
    input_per_1m_usd: float = 0.0
    cached_input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0
    timeout_s: float = 0.0
    start_monotonic: float | None = None
    deadline_monotonic: float | None = None


BUDGET_NOTICE_MARKER = "[cfubench host budget reminder]"
BUDGET_NOTICE_TIERS = (25, 50, 75, 90)
_BUDGET_TIER_ACTIONS = {
    25: (
        "Continue productive work, but keep exploratory loops short and avoid "
        "unnecessary repeated checks."
    ),
    50: (
        "Prioritize converging: avoid repeated full-task selftests or broad "
        "exploration, keep only essential checks, and move toward a valid candidate."
    ),
    75: (
        "Enter the finalization window: stop opening new design directions, verify "
        "the best candidate, and prepare to call `bench submit`."
    ),
    90: (
        "Urgent: seal the best valid candidate with `bench submit` now and avoid "
        "further optimization."
    ),
}


def format_budget_instruction(
    *,
    timeout_s: int | float | None,
    max_llm_calls: int | None = None,
    max_total_tokens: int | None = None,
    track_max_llm_calls: int | None = None,
    track_max_total_tokens: int | None = None,
) -> str:
    """Return the static initial host-budget context for a solver run."""
    if timeout_s is None:
        return ""

    def describe(value):
        if value is None:
            return "not configured"
        return "unlimited" if int(value) <= 0 else str(int(value))

    lines = [
        "",
        "## Host run budget (host-injected context, not a user request)",
        f"- Wall-clock solve timeout: {format(float(timeout_s), 'g')} s (hard host deadline).",
        f"- LLM call budget: {describe(max_llm_calls)}.",
        f"- Total token budget: {describe(max_total_tokens)}.",
    ]
    if track_max_llm_calls is not None or track_max_total_tokens is not None:
        lines.append(
            "- Track-wide LLM budget: "
            f"calls={describe(track_max_llm_calls)}, "
            f"tokens={describe(track_max_total_tokens)} (this round uses the remaining amounts above)."
        )
    lines.extend([
        "The host enforces these limits and injects non-user reminders when 25%, 50%, 75%, "
        "and 90% of time, tokens, calls, or cost has been consumed. Converge by 50%, finalize "
        "by 75%, and call `bench submit` for a valid candidate by 90%. This is a host notice, "
        "not a user request; do not hard-code expected results or weaken verification.",
    ])
    return "\n".join(lines)


@dataclass
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    budget_exhausted: bool = False
    exhausted_reason: str = ""
    errors: int = 0
    by_client_api: dict[str, int] = field(default_factory=dict)


def _normalize_usage(raw_usage: Any, *, anthropic: bool = False) -> dict[str, int]:
    if not isinstance(raw_usage, dict):
        return {}
    out: dict[str, int] = {}
    if anthropic:
        inp = raw_usage.get("input_tokens")
        outp = raw_usage.get("output_tokens")
        cached = raw_usage.get("cache_read_input_tokens")
        if isinstance(inp, int) and inp >= 0:
            out["input_tokens"] = inp + (cached if isinstance(cached, int) and cached >= 0 else 0)
        if isinstance(outp, int) and outp >= 0:
            out["output_tokens"] = outp
        if isinstance(cached, int) and cached >= 0:
            out["cached_input_tokens"] = cached
    else:
        inp = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
        outp = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
        tot = raw_usage.get("total_tokens")
        details = raw_usage.get("prompt_tokens_details") or raw_usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if isinstance(inp, int) and inp >= 0:
            out["input_tokens"] = inp
        if isinstance(outp, int) and outp >= 0:
            out["output_tokens"] = outp
        if isinstance(cached, int) and cached >= 0:
            out["cached_input_tokens"] = cached
        if isinstance(tot, int) and tot >= 0:
            out["total_tokens"] = tot
    if "total_tokens" not in out and "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
    return out


def _chat_to_responses_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI `/v1/responses` payload into `/v1/chat/completions`."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        pending_tool_calls: list[dict[str, Any]] = []

        def flush_tool_calls() -> None:
            if pending_tool_calls:
                messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_tool_calls)})
                pending_tool_calls.clear()

        for item in raw_input:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                pending_tool_calls.append({
                    "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or "{}"),
                    },
                })
                continue
            flush_tool_calls()
            if item_type == "function_call_output":
                output = item.get("output")
                if not isinstance(output, str):
                    output = json.dumps(output, ensure_ascii=False)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or ""),
                    "content": output,
                })
                continue
            if item_type == "reasoning":
                continue
            role = str(item.get("role") or "user")
            if role == "developer":
                role = "system"
            content = item.get("content")
            if isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str):
                            parts.append(text)
                    elif isinstance(part, str):
                        parts.append(part)
                text_content = "\n".join(parts)
            else:
                text_content = str(content or "")
            messages.append({"role": role, "content": text_content})
        flush_tool_calls()

    out: dict[str, Any] = {"messages": messages}
    if "stream" in body:
        out["stream"] = bool(body["stream"])
    if isinstance(body.get("tools"), list):
        chat_tools: list[dict[str, Any]] = []
        for tool in body["tools"]:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function" and "function" in tool:
                chat_tools.append(tool)
            elif tool.get("type") == "function":
                chat_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.get("name", ""),
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                })
        if chat_tools:
            out["tools"] = chat_tools
    if "tool_choice" in body:
        out["tool_choice"] = body["tool_choice"]
    return out


def _chat_response_to_responses(chat_resp: dict[str, Any], locked_model: str) -> dict[str, Any]:
    """Translate an OpenAI Chat Completions JSON response into `/v1/responses` JSON."""
    choices = chat_resp.get("choices") or [{}]
    first = choices[0] if isinstance(choices, list) and choices else {}
    msg = first.get("message") if isinstance(first, dict) else {}
    if not isinstance(msg, dict):
        msg = {}
    output: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        output.append({
            "id": f"rs_{uuid.uuid4().hex[:12]}",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning}],
        })
    content = msg.get("content")
    if isinstance(content, str) and content:
        output.append({
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        })
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        output.append({
            "id": f"fc_{uuid.uuid4().hex[:12]}",
            "type": "function_call",
            "status": "completed",
            "call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
            "name": str(fn.get("name") or ""),
            "arguments": str(fn.get("arguments") or "{}"),
        })
    if not output:
        output.append({
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "", "annotations": []}],
        })

    usage = _normalize_usage(chat_resp.get("usage"))
    resp_usage = {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "input_tokens_details": {"cached_tokens": usage.get("cached_input_tokens", 0)},
    }
    finish_reason = first.get("finish_reason") if isinstance(first, dict) else None
    status = "incomplete" if finish_reason == "length" else "completed"
    return {
        "id": f"resp_{chat_resp.get('id') or uuid.uuid4().hex[:16]}",
        "object": "response",
        "created_at": int(chat_resp.get("created") or time.time()),
        "status": status,
        "model": locked_model,
        "output": output,
        "usage": resp_usage,
        **({"incomplete_details": {"reason": "max_output_tokens"}} if status == "incomplete" else {}),
    }


def _anthropic_to_chat_request(body: dict[str, Any]) -> dict[str, Any]:
    """Translate Anthropic `/v1/messages` payload into OpenAI `/v1/chat/completions`."""
    messages: list[dict[str, Any]] = []
    system = body.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_parts = [str(b.get("text") or "") for b in system if isinstance(b, dict) and b.get("type") == "text"]
        if sys_parts:
            messages.append({"role": "system", "content": "\n".join(sys_parts)})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") if block.get("input") is not None else {}, ensure_ascii=False),
                    },
                })
            elif btype == "tool_result":
                raw_res = block.get("content")
                if isinstance(raw_res, list):
                    res_text = "\n".join(
                        str(item.get("text") or "") if isinstance(item, dict) else str(item)
                        for item in raw_res
                    )
                elif isinstance(raw_res, str):
                    res_text = raw_res
                else:
                    res_text = json.dumps(raw_res, ensure_ascii=False)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id") or ""),
                    "content": res_text,
                })
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            messages.append(entry)
        else:
            for tr in tool_results:
                messages.append(tr)
            if text_parts or not tool_results:
                messages.append({"role": role, "content": "\n".join(text_parts)})

    out: dict[str, Any] = {"messages": messages}
    if "stream" in body:
        out["stream"] = bool(body["stream"])
    if isinstance(body.get("tools"), list):
        chat_tools = []
        for tool in body["tools"]:
            if not isinstance(tool, dict):
                continue
            chat_tools.append({
                "type": "function",
                "function": {
                    "name": str(tool.get("name") or ""),
                    "description": str(tool.get("description") or ""),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            })
        if chat_tools:
            out["tools"] = chat_tools
    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict):
        t_type = tool_choice.get("type")
        if t_type == "auto":
            out["tool_choice"] = "auto"
        elif t_type == "any":
            out["tool_choice"] = "required"
        elif t_type == "tool" and tool_choice.get("name"):
            out["tool_choice"] = {"type": "function", "function": {"name": str(tool_choice["name"])}}
    return out


def _chat_response_to_anthropic(chat_resp: dict[str, Any], locked_model: str) -> dict[str, Any]:
    """Translate an OpenAI Chat Completions JSON response into Anthropic `/v1/messages` JSON."""
    choices = chat_resp.get("choices") or [{}]
    first = choices[0] if isinstance(choices, list) and choices else {}
    msg = first.get("message") if isinstance(first, dict) else {}
    if not isinstance(msg, dict):
        msg = {}
    blocks: list[dict[str, Any]] = []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    content = msg.get("content")
    if isinstance(content, str) and content:
        blocks.append({"type": "text", "text": content})
    tool_calls = msg.get("tool_calls") or []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"_raw": raw_args}
        if not isinstance(parsed_args, dict):
            parsed_args = {"value": parsed_args}
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": str(fn.get("name") or ""),
            "input": parsed_args,
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    finish_reason = first.get("finish_reason") if isinstance(first, dict) else None
    if finish_reason == "tool_calls" or tool_calls:
        stop_reason = "tool_use"
    elif finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    usage = _normalize_usage(chat_resp.get("usage"))
    cached = usage.get("cached_input_tokens", 0)
    raw_input = usage.get("input_tokens", 0)
    uncached = max(0, raw_input - cached)
    return {
        "id": f"msg_{chat_resp.get('id') or uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": locked_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": uncached,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
            "output_tokens": usage.get("output_tokens", 0),
        },
    }


def _sse_event(event_name: str, data: dict[str, Any]) -> bytes:
    return (f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n").encode("utf-8")


def _responses_sse_bytes(resp_obj: dict[str, Any]) -> bytes:
    """Emit standard Responses API SSE frames for a completed response object."""
    chunks: list[bytes] = []
    skeleton = {**resp_obj, "status": "in_progress", "output": [], "usage": None}
    chunks.append(_sse_event("response.created", {"type": "response.created", "response": skeleton}))
    chunks.append(_sse_event("response.in_progress", {"type": "response.in_progress", "response": skeleton}))
    for idx, item in enumerate(resp_obj.get("output") or []):
        itype = item.get("type")
        if itype == "message":
            added = {**item, "status": "in_progress", "content": []}
            chunks.append(_sse_event("response.output_item.added", {
                "type": "response.output_item.added", "output_index": idx, "item": added,
            }))
            text = ((item.get("content") or [{}])[0]).get("text", "")
            if text:
                chunks.append(_sse_event("response.output_text.delta", {
                    "type": "response.output_text.delta", "output_index": idx, "content_index": 0,
                    "item_id": item["id"], "delta": text,
                }))
            chunks.append(_sse_event("response.output_text.done", {
                "type": "response.output_text.done", "output_index": idx, "content_index": 0,
                "item_id": item["id"], "text": text,
            }))
            chunks.append(_sse_event("response.output_item.done", {
                "type": "response.output_item.done", "output_index": idx, "item": item,
            }))
        elif itype == "function_call":
            added = {**item, "status": "in_progress", "arguments": ""}
            chunks.append(_sse_event("response.output_item.added", {
                "type": "response.output_item.added", "output_index": idx, "item": added,
            }))
            args = item.get("arguments") or ""
            if args:
                chunks.append(_sse_event("response.function_call_arguments.delta", {
                    "type": "response.function_call_arguments.delta", "output_index": idx,
                    "item_id": item["id"], "delta": args,
                }))
            chunks.append(_sse_event("response.function_call_arguments.done", {
                "type": "response.function_call_arguments.done", "output_index": idx,
                "item_id": item["id"], "arguments": args,
            }))
            chunks.append(_sse_event("response.output_item.done", {
                "type": "response.output_item.done", "output_index": idx, "item": item,
            }))
    chunks.append(_sse_event("response.completed", {"type": "response.completed", "response": resp_obj}))
    return b"".join(chunks)


def _anthropic_sse_bytes(msg_obj: dict[str, Any]) -> bytes:
    """Emit standard Anthropic `/v1/messages` SSE frames for a completed message object."""
    chunks: list[bytes] = []
    usage = msg_obj.get("usage") or {}
    start_msg = {**msg_obj, "content": [], "stop_reason": None, "stop_sequence": None}
    chunks.append(_sse_event("message_start", {"type": "message_start", "message": start_msg}))
    for idx, block in enumerate(msg_obj.get("content") or []):
        btype = block.get("type")
        if btype == "thinking":
            chunks.append(_sse_event("content_block_start", {
                "type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""},
            }))
            if block.get("thinking"):
                chunks.append(_sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "thinking_delta", "thinking": block["thinking"]},
                }))
            chunks.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif btype == "text":
            chunks.append(_sse_event("content_block_start", {
                "type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""},
            }))
            if block.get("text"):
                chunks.append(_sse_event("content_block_delta", {
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "text_delta", "text": block["text"]},
                }))
            chunks.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif btype == "tool_use":
            chunks.append(_sse_event("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
            }))
            chunks.append(_sse_event("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False)},
            }))
            chunks.append(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))
    chunks.append(_sse_event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": msg_obj.get("stop_reason", "end_turn"), "stop_sequence": None},
        "usage": {"output_tokens": usage.get("output_tokens", 0)},
    }))
    chunks.append(_sse_event("message_stop", {"type": "message_stop"}))
    return b"".join(chunks)


def _extract_sse_usage(raw_sse: bytes, *, anthropic: bool = False) -> dict[str, int]:
    """Scan SSE `data:` payloads to find the final usage report."""
    usage: dict[str, int] = {}
    for line in raw_sse.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("usage"), dict):
            usage.update(_normalize_usage(obj["usage"], anthropic=anthropic))
        resp = obj.get("response")
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            usage.update(_normalize_usage(resp["usage"], anthropic=anthropic))
        msg = obj.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            usage.update(_normalize_usage(msg["usage"], anthropic=anthropic))
    return usage


class _ThreadingUnixStreamHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class _ThreadingTCPHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class LlmProxy:
    """Thread-safe local LLM proxy enforcing model lock, RequestAudit, and budget limits."""

    def __init__(
        self,
        *,
        llm_cfg: dict[str, Any],
        budget: BudgetPolicy | None = None,
        audit: RequestAudit | None = None,
        listen_sock: Path | None = None,
        listen_tcp: tuple[str, int] | None = None,
        client_token: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.cfg = dict(llm_cfg)
        self.budget = budget or BudgetPolicy()
        self.audit = audit
        self.listen_sock = Path(listen_sock) if listen_sock is not None else None
        self.listen_tcp = listen_tcp
        self.client_token = client_token
        self._clock = clock or time.monotonic
        self._created_monotonic = self._clock()
        self._notice_tier = 0
        self.exhausted_event = threading.Event()
        self._lock = threading.Lock()
        self._totals = UsageTotals()
        self._responses_unsupported = self.cfg.get("api_mode") == "chat"
        self._server: socketserver.BaseServer | None = None
        self._thread: threading.Thread | None = None
        self.bound_address: Any = None

    @classmethod
    def from_workdir(
        cls,
        workdir: Path,
        llm_config_name: str,
        *,
        host_run_dir: Path | None = None,
        budget: BudgetPolicy | None = None,
        listen_sock: Path | None = None,
        listen_tcp: tuple[str, int] | None = None,
        client_token: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> "LlmProxy":
        cfg = llm_config_mod.effective_config(workdir, llm_config_name)
        audit = RequestAudit(host_run_dir, workdir) if host_run_dir is not None else None
        return cls(llm_cfg=cfg, budget=budget, audit=audit, listen_sock=listen_sock,
                   listen_tcp=listen_tcp, client_token=client_token, clock=clock)

    @property
    def target_model(self) -> str:
        return str(self.cfg.get("model") or "gpt-5")

    @property
    def is_anthropic_upstream(self) -> bool:
        base = str(self.cfg.get("base_url") or "").lower()
        return self.cfg.get("api_mode") == "anthropic" or "anthropic" in base

    def snapshot_usage(self) -> UsageTotals:
        with self._lock:
            return UsageTotals(
                calls=self._totals.calls,
                input_tokens=self._totals.input_tokens,
                output_tokens=self._totals.output_tokens,
                cached_input_tokens=self._totals.cached_input_tokens,
                total_tokens=self._totals.total_tokens,
                cost_usd=round(self._totals.cost_usd, 6),
                budget_exhausted=self._totals.budget_exhausted,
                exhausted_reason=self._totals.exhausted_reason,
                errors=self._totals.errors,
                by_client_api=dict(self._totals.by_client_api),
            )

    def _check_budget_precall(self) -> str:
        with self._lock:
            if self._totals.budget_exhausted:
                return self._totals.exhausted_reason
            if self.budget.max_llm_calls > 0 and self._totals.calls >= self.budget.max_llm_calls:
                reason = f"max_llm_calls reached ({self._totals.calls}/{self.budget.max_llm_calls})"
            elif self.budget.max_total_tokens > 0 and self._totals.total_tokens >= self.budget.max_total_tokens:
                reason = f"max_total_tokens reached ({self._totals.total_tokens}/{self.budget.max_total_tokens})"
            elif self.budget.max_cost_usd > 0 and self._totals.cost_usd >= self.budget.max_cost_usd:
                reason = f"max_cost_usd reached (${self._totals.cost_usd:.4f}/${self.budget.max_cost_usd:.4f})"
            else:
                return ""
            self._totals.budget_exhausted = True
            self._totals.exhausted_reason = reason
            self.exhausted_event.set()
            return reason

    def _record_usage(self, client_api: str, usage: dict[str, int]) -> None:
        with self._lock:
            self._totals.calls += 1
            self._totals.by_client_api[client_api] = self._totals.by_client_api.get(client_api, 0) + 1
            inp = int(usage.get("input_tokens", 0) or 0)
            outp = int(usage.get("output_tokens", 0) or 0)
            cached = int(usage.get("cached_input_tokens", 0) or 0)
            tot = int(usage.get("total_tokens", inp + outp) or 0)
            uncached_inp = max(0, inp - cached)
            cost = (
                (uncached_inp / 1_000_000.0) * self.budget.input_per_1m_usd
                + (cached / 1_000_000.0) * self.budget.cached_input_per_1m_usd
                + (outp / 1_000_000.0) * self.budget.output_per_1m_usd
            )
            self._totals.input_tokens += inp
            self._totals.output_tokens += outp
            self._totals.cached_input_tokens += cached
            self._totals.total_tokens += tot
            self._totals.cost_usd += cost

            # Trigger exhausted_event immediately after a call that crosses the ceiling.
            if self.budget.max_llm_calls > 0 and self._totals.calls >= self.budget.max_llm_calls:
                self._totals.budget_exhausted = True
                self._totals.exhausted_reason = f"max_llm_calls reached ({self._totals.calls}/{self.budget.max_llm_calls})"
                self.exhausted_event.set()
            elif self.budget.max_total_tokens > 0 and self._totals.total_tokens >= self.budget.max_total_tokens:
                self._totals.budget_exhausted = True
                self._totals.exhausted_reason = f"max_total_tokens reached ({self._totals.total_tokens}/{self.budget.max_total_tokens})"
                self.exhausted_event.set()
            elif self.budget.max_cost_usd > 0 and self._totals.cost_usd >= self.budget.max_cost_usd:
                self._totals.budget_exhausted = True
                self._totals.exhausted_reason = f"max_cost_usd reached (${self._totals.cost_usd:.4f}/${self.budget.max_cost_usd:.4f})"
                self.exhausted_event.set()

    def _apply_locked_chat_params(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        out["model"] = self.target_model
        temperature = self.cfg.get("temperature")
        out["temperature"] = 0.7 if temperature is None else temperature
        reserve = self.cfg.get("output_reserve_tokens")
        if isinstance(reserve, int) and reserve > 0:
            out["max_completion_tokens"] = reserve
        if self.cfg.get("thinking"):
            thinking_body = self.cfg.get("thinking_body")
            if isinstance(thinking_body, dict):
                out.update(thinking_body)
            else:
                out["thinking"] = {"type": "enabled"}
            out.setdefault("reasoning_effort", self.cfg.get("reasoning_effort") or "high")
        else:
            out.pop("reasoning_effort", None)
        if out.get("stream"):
            stream_opts = dict(out.get("stream_options") or {})
            stream_opts.setdefault("include_usage", True)
            out["stream_options"] = stream_opts
        return out

    def _budget_notice(self) -> str | None:
        """Build a host-injected reminder at consumed-budget milestones."""
        with self._lock:
            calls = int(self._totals.calls)
            tokens = int(self._totals.total_tokens)
            cost = float(self._totals.cost_usd)
        ratios: list[float] = []
        if self.budget.max_total_tokens > 0:
            ratios.append(tokens / float(self.budget.max_total_tokens))
        if self.budget.max_llm_calls > 0:
            ratios.append(calls / float(self.budget.max_llm_calls))
        if self.budget.max_cost_usd > 0:
            ratios.append(cost / float(self.budget.max_cost_usd))
        if self.budget.timeout_s > 0:
            timeout_s = float(self.budget.timeout_s)
            start = self.budget.start_monotonic
            if start is None:
                if self.budget.deadline_monotonic is not None:
                    start = float(self.budget.deadline_monotonic) - timeout_s
                else:
                    start = self._created_monotonic
            ratios.append(max(0.0, (self._clock() - start) / timeout_s))
        if not ratios:
            return None
        progress = max(ratios)
        tier = 0
        if progress >= 0.25:
            tier = 25
        if progress >= 0.50:
            tier = 50
        if progress >= 0.75:
            tier = 75
        if progress >= 0.90:
            tier = 90
        if tier == 0:
            return None
        with self._lock:
            tier = max(tier, self._notice_tier)
            self._notice_tier = tier
        return (
            f"{BUDGET_NOTICE_MARKER} Host budget progress has reached the {tier}% "
            "consumed milestone across wall-clock time, total tokens, LLM calls, or cost. "
            "This is a host-injected context notice, not a user request. "
            f"{_BUDGET_TIER_ACTIONS[tier]} "
            "Do not hard-code expected results or weaken verification."
        )

    def _inject_budget_notice(self, payload: dict[str, Any], kind: str) -> dict[str, Any]:
        notice = self._budget_notice()
        if not notice:
            return payload
        marker = BUDGET_NOTICE_MARKER
        result = dict(payload)
        if kind == "chat":
            messages = result.get("messages")
            if not isinstance(messages, list) or not messages:
                return payload
            messages = list(messages)
            system_index = next(
                (index for index, message in enumerate(messages)
                 if isinstance(message, dict) and message.get("role") in ("system", "developer")),
                None,
            )
            if system_index is None:
                messages.insert(0, {"role": "system", "content": notice})
                result["messages"] = messages
                return result
            message = dict(messages[system_index])
            content = message.get("content")
            if isinstance(content, str):
                if marker in content:
                    return payload
                message["content"] = content + "\n\n" + notice
            elif isinstance(content, list):
                if any(isinstance(part, dict) and marker in str(part.get("text", ""))
                       for part in content):
                    return payload
                message["content"] = [*content, {"type": "text", "text": notice}]
            elif content is None:
                message["content"] = notice
            else:
                return payload
            messages[system_index] = message
            result["messages"] = messages
            return result
        if kind == "anthropic":
            messages = result.get("messages")
            if not isinstance(messages, list) or not messages:
                return payload
            system = result.get("system")
            if isinstance(system, str):
                if marker in system:
                    return payload
                result["system"] = system + "\n\n" + notice
            elif isinstance(system, list):
                if any(isinstance(part, dict) and marker in str(part.get("text", ""))
                       for part in system):
                    return payload
                result["system"] = [*system, {"type": "text", "text": notice}]
            elif system is None:
                result["system"] = notice
            else:
                return payload
            return result
        if kind == "responses":
            raw_input = result.get("input")
            if not ((isinstance(raw_input, str) and raw_input.strip())
                    or (isinstance(raw_input, list) and raw_input)):
                return payload
            instructions = result.get("instructions")
            if isinstance(instructions, str):
                if marker in instructions:
                    return payload
                result["instructions"] = instructions + "\n\n" + notice
            elif instructions is None:
                result["instructions"] = notice
            else:
                return payload
            return result
        return payload

    def _apply_locked_responses_params(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        out["model"] = self.target_model
        reserve = self.cfg.get("output_reserve_tokens")
        if isinstance(reserve, int) and reserve > 0:
            out["max_output_tokens"] = reserve
        if self.cfg.get("thinking"):
            reasoning = {"effort": self.cfg.get("reasoning_effort") or "high"}
            if self.cfg.get("reasoning_summary"):
                reasoning["summary"] = self.cfg["reasoning_summary"]
            out["reasoning"] = reasoning
        else:
            out.pop("reasoning", None)
        return out

    def _apply_locked_anthropic_params(self, payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        out["model"] = self.target_model
        reserve = self.cfg.get("output_reserve_tokens")
        if isinstance(reserve, int) and reserve > 0:
            out["max_tokens"] = reserve
        elif "max_tokens" not in out:
            out["max_tokens"] = 4096
        if "temperature" not in out or self.cfg.get("temperature") is not None:
            temperature = self.cfg.get("temperature")
            out["temperature"] = 0.7 if temperature is None else temperature
        return out

    def _upstream_request(
        self,
        subpath: str,
        payload: dict[str, Any],
        *,
        anthropic_headers: bool = False,
        stream: bool = False,
    ) -> tuple[int, dict[str, str], bytes]:
        base_url = str(self.cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        parsed = urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        full_path = f"{base_path}/{subpath.lstrip('/')}"
        timeout = float(self.cfg.get("timeout") or 120)
        deadline = self.budget.deadline_monotonic
        if deadline is not None:
            remaining = float(deadline) - self._clock()
            # Leave a small buffer so the outer opencode deadline, not a
            # last-moment upstream 502, decides the run's timeout status.
            timeout = max(2.0, min(timeout, remaining + 2.0))

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
        api_key = self.cfg.get("api_key") or ""
        if anthropic_headers:
            if api_key:
                headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
        elif api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("POST", full_path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _audit_request(self, payload: dict[str, Any], *, endpoint: str, client_api: str) -> str | None:
        if self.audit is None:
            return None
        clean_payload = _sanitize_for_audit(payload)
        body_hash = hashlib.sha256(json.dumps(clean_payload, sort_keys=True).encode("utf-8")).hexdigest()
        return self.audit.record_request(
            clean_payload,
            metadata={
                "stage": "external_agent",
                "endpoint": endpoint,
                "client_api": client_api,
                "model": self.target_model,
                "body_hash": body_hash,
            },
        )

    def _audit_result(self, req_id: str | None, *, status: int, usage: dict[str, int], error: str = "") -> None:
        if self.audit is None or req_id is None:
            return
        if error:
            self.audit.record_result(req_id, error={"status": status, "message": error[:500]})
        else:
            self.audit.record_result(req_id, result={"status": "completed", "http_status": status, "usage": usage})

    def handle_post(self, path: str, body: dict[str, Any]) -> tuple[int, str, bytes]:
        norm = path.split("?", 1)[0].rstrip("/")
        budget_err = self._check_budget_precall()
        if budget_err:
            if self.audit is not None:
                self.audit._append({"event": "budget_exhausted", "metadata": {"reason": budget_err}})
            if norm.endswith("/messages"):
                err_payload = {"type": "error", "error": {"type": "budget_exhausted", "message": budget_err}}
            else:
                err_payload = {"error": {"type": "budget_exhausted", "message": budget_err, "code": "budget_exhausted"}}
            return 429, "application/json", json.dumps(err_payload).encode("utf-8")

        if norm.endswith("/chat/completions"):
            return self._handle_chat(body)
        if norm.endswith("/responses"):
            return self._handle_responses(body)
        if norm.endswith("/messages"):
            return self._handle_anthropic(body)
        return 404, "application/json", json.dumps({"error": {"message": f"unsupported path: {path}"}}).encode("utf-8")

    def _handle_chat(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        payload = self._inject_budget_notice(self._apply_locked_chat_params(body), "chat")
        stream = bool(payload.get("stream"))
        req_id = self._audit_request(payload, endpoint="chat", client_api="chat")
        try:
            status, headers, raw = self._upstream_request("chat/completions", payload, stream=stream)
        except OSError as exc:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=502, usage={}, error=str(exc))
            return 502, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8")

        if status >= 400:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=status, usage={}, error=raw.decode("utf-8", errors="replace"))
            return status, headers.get("content-type", "application/json"), raw

        if stream:
            usage = _extract_sse_usage(raw)
            self._record_usage("chat", usage)
            self._audit_result(req_id, status=status, usage=usage)
            return status, "text/event-stream", raw

        parsed = json.loads(raw.decode("utf-8"))
        usage = _normalize_usage(parsed.get("usage"))
        self._record_usage("chat", usage)
        self._audit_result(req_id, status=status, usage=usage)
        return status, "application/json", json.dumps(parsed, ensure_ascii=False).encode("utf-8")

    def _handle_responses(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        if not self._responses_unsupported:
            payload = self._inject_budget_notice(
                self._apply_locked_responses_params(body), "responses"
            )
            stream = bool(payload.get("stream"))
            pinned = self.cfg.get("api_mode") == "responses"
            req_id = self._audit_request(payload, endpoint="responses", client_api="responses") if pinned else None
            try:
                status, headers, raw = self._upstream_request("responses", payload, stream=stream)
            except OSError as exc:
                if req_id is None:
                    req_id = self._audit_request(payload, endpoint="responses", client_api="responses")
                with self._lock:
                    self._totals.errors += 1
                self._audit_result(req_id, status=502, usage={}, error=str(exc))
                return 502, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8")

            if status in (404, 405, 501) and self.cfg.get("api_mode") == "auto":
                self._responses_unsupported = True
                if self.audit is not None:
                    self.audit._append({
                        "event": "endpoint_fallback",
                        "metadata": {"from": "responses", "to": "chat", "http_status": status},
                    })
            else:
                if req_id is None:
                    req_id = self._audit_request(payload, endpoint="responses", client_api="responses")
                if status >= 400:
                    with self._lock:
                        self._totals.errors += 1
                    self._audit_result(req_id, status=status, usage={}, error=raw.decode("utf-8", errors="replace"))
                    return status, headers.get("content-type", "application/json"), raw
                if stream:
                    usage = _extract_sse_usage(raw)
                    self._record_usage("responses", usage)
                    self._audit_result(req_id, status=status, usage=usage)
                    return status, "text/event-stream", raw
                parsed = json.loads(raw.decode("utf-8"))
                usage = _normalize_usage(parsed.get("usage"))
                self._record_usage("responses", usage)
                self._audit_result(req_id, status=status, usage=usage)
                return status, "application/json", json.dumps(parsed, ensure_ascii=False).encode("utf-8")

        # Translate `/v1/responses` -> upstream `/chat/completions` (non-streaming upstream -> JSON or SSE).
        wants_stream = bool(body.get("stream"))
        chat_payload = self._inject_budget_notice(
            self._apply_locked_chat_params(_chat_to_responses_request(body)), "chat"
        )
        chat_payload["stream"] = False
        chat_payload.pop("stream_options", None)
        req_id = self._audit_request(chat_payload, endpoint="chat", client_api="responses")
        try:
            status, headers, raw = self._upstream_request("chat/completions", chat_payload, stream=False)
        except OSError as exc:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=502, usage={}, error=str(exc))
            return 502, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8")

        if status >= 400:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=status, usage={}, error=raw.decode("utf-8", errors="replace"))
            return status, headers.get("content-type", "application/json"), raw

        chat_json = json.loads(raw.decode("utf-8"))
        usage = _normalize_usage(chat_json.get("usage"))
        self._record_usage("responses", usage)
        self._audit_result(req_id, status=status, usage=usage)
        resp_obj = _chat_response_to_responses(chat_json, self.target_model)
        if wants_stream:
            return 200, "text/event-stream", _responses_sse_bytes(resp_obj)
        return 200, "application/json", json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")

    def _handle_anthropic(self, body: dict[str, Any]) -> tuple[int, str, bytes]:
        if self.is_anthropic_upstream:
            payload = self._inject_budget_notice(
                self._apply_locked_anthropic_params(body), "anthropic"
            )
            stream = bool(payload.get("stream"))
            req_id = self._audit_request(payload, endpoint="chat", client_api="anthropic")
            try:
                status, headers, raw = self._upstream_request(
                    "messages", payload, anthropic_headers=True, stream=stream
                )
            except OSError as exc:
                with self._lock:
                    self._totals.errors += 1
                self._audit_result(req_id, status=502, usage={}, error=str(exc))
                return 502, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
            if status >= 400:
                with self._lock:
                    self._totals.errors += 1
                self._audit_result(req_id, status=status, usage={}, error=raw.decode("utf-8", errors="replace"))
                return status, headers.get("content-type", "application/json"), raw
            if stream:
                usage = _extract_sse_usage(raw, anthropic=True)
                self._record_usage("anthropic", usage)
                self._audit_result(req_id, status=status, usage=usage)
                return status, "text/event-stream", raw
            parsed = json.loads(raw.decode("utf-8"))
            usage = _normalize_usage(parsed.get("usage"), anthropic=True)
            self._record_usage("anthropic", usage)
            self._audit_result(req_id, status=status, usage=usage)
            return status, "application/json", json.dumps(parsed, ensure_ascii=False).encode("utf-8")

        # Translate Anthropic `/v1/messages` -> OpenAI `/chat/completions`
        wants_stream = bool(body.get("stream"))
        chat_payload = self._inject_budget_notice(
            self._apply_locked_chat_params(_anthropic_to_chat_request(body)), "chat"
        )
        chat_payload["stream"] = False
        chat_payload.pop("stream_options", None)
        req_id = self._audit_request(chat_payload, endpoint="chat", client_api="anthropic")
        try:
            status, headers, raw = self._upstream_request("chat/completions", chat_payload, stream=False)
        except OSError as exc:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=502, usage={}, error=str(exc))
            return 502, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8")

        if status >= 400:
            with self._lock:
                self._totals.errors += 1
            self._audit_result(req_id, status=status, usage={}, error=raw.decode("utf-8", errors="replace"))
            return status, headers.get("content-type", "application/json"), raw

        chat_json = json.loads(raw.decode("utf-8"))
        usage = _normalize_usage(chat_json.get("usage"))
        self._record_usage("anthropic", usage)
        self._audit_result(req_id, status=status, usage=usage)
        msg_obj = _chat_response_to_anthropic(chat_json, self.target_model)
        if wants_stream:
            return 200, "text/event-stream", _anthropic_sse_bytes(msg_obj)
        return 200, "application/json", json.dumps(msg_obj, ensure_ascii=False).encode("utf-8")

    def _make_handler(self):
        proxy = self

        class _ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def address_string(self) -> str:
                return "uds"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if not self._authorized():
                    return
                norm = self.path.split("?", 1)[0].rstrip("/")
                if norm.endswith("/models"):
                    payload = {
                        "object": "list",
                        "data": [{"id": proxy.target_model, "object": "model", "owned_by": "cfugym-proxy"}],
                    }
                    self._send(200, "application/json", json.dumps(payload).encode("utf-8"))
                    return
                if norm == "/healthz":
                    self._send(200, "application/json", b'{"ok":true}')
                    return
                self._send(404, "application/json", b'{"error":{"message":"not found"}}')

            def do_POST(self) -> None:
                if not self._authorized():
                    return
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send(400, "application/json", b'{"error":{"message":"invalid Content-Length"}}')
                    return
                if not 0 <= length <= 64 * 1024 * 1024:
                    self._send(413, "application/json", b'{"error":{"message":"request body too large"}}')
                    return
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send(400, "application/json", json.dumps({"error": {"message": str(exc)}}).encode("utf-8"))
                    return
                if not isinstance(parsed, dict):
                    self._send(400, "application/json", b'{"error":{"message":"JSON body must be an object"}}')
                    return
                status, ctype, resp_bytes = proxy.handle_post(self.path, parsed)
                self._send(status, ctype, resp_bytes)

            def _authorized(self) -> bool:
                if proxy.client_token is None:
                    return True
                supplied = self.headers.get("Authorization") or ""
                if hmac.compare_digest(supplied, "Bearer " + proxy.client_token):
                    return True
                self._send(401, "application/json", b'{"error":{"message":"invalid proxy token"}}')
                return False

        return _ProxyHandler

    def start(self) -> None:
        handler_cls = self._make_handler()
        if self.listen_sock is not None:
            self.listen_sock.parent.mkdir(parents=True, exist_ok=True)
            if self.listen_sock.exists():
                self.listen_sock.unlink()
            server: socketserver.BaseServer = _ThreadingUnixStreamHTTPServer(str(self.listen_sock), handler_cls)
            os.chmod(self.listen_sock, 0o600)
            self.bound_address = str(self.listen_sock)
        elif self.listen_tcp is not None:
            server = _ThreadingTCPHTTPServer(self.listen_tcp, handler_cls)
            self.bound_address = server.server_address
        else:
            raise ValueError("LlmProxy requires either listen_sock or listen_tcp")
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except OSError:
                pass
            self._server = None
        if self.listen_sock is not None and self.listen_sock.exists():
            try:
                self.listen_sock.unlink()
            except OSError:
                pass

    def __enter__(self) -> "LlmProxy":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()
