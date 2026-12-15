"""Small OpenAI SDK adapter used by the CFU design graph.

Token usage is recorded into a module-level ledger so that the surrounding
graph can report per-stage and cumulative token consumption. The stage active
during a call is the one set by :func:`set_stage` (the graph node wrapper sets
it before each node runs).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, is_dataclass, replace
from types import SimpleNamespace
from typing import Any, Callable

from . import context_budget, failures, processes, request_audit, source_visibility, tools as tools_mod

DEFAULT_MODEL = "gpt-5"
# Reasoning/thinking is OFF unless a config opts in. ``reasoning_effort`` values
# follow the OpenAI spelling; ``thinking_body`` lets a gateway use its own switch
# shape (default: {"thinking": {"type": "enabled"}}).
DEFAULT_REASONING_EFFORT = "medium"
VALID_REASONING_EFFORTS = ("minimal", "low", "medium", "high")
# OpenAI/Azure reasoning models hide chain-of-thought and expose a summary only
# when the Responses request asks for one; "auto" lets the provider choose.
DEFAULT_REASONING_SUMMARY = "auto"
DEFAULT_THINKING_BODY: dict[str, Any] = {"thinking": {"type": "enabled"}}
# Bounded tool loop defaults: rounds are model turns that may use tools, calls
# per round caps parallel fan-out, and total calls caps the whole step.
DEFAULT_MAX_TOOL_ROUNDS = 40
DEFAULT_MAX_TOOL_CALLS_PER_ROUND = 4
DEFAULT_MAX_TOOL_CALLS = 160
DEFAULT_MAX_TOOL_RETRIES = 20


def tool_failure_feedback(reason: str, used: int, limit: int) -> tuple[str, int, bool]:
    """Grant a corrective model turn, never blindly replay a side-effecting tool."""
    if used >= limit:
        return f"{reason}\nTool retry budget exhausted ({used}/{limit}).", used, True
    used += 1
    return (
        f"{reason}\nTool call failed. Correct the call or the underlying work, then retry "
        f"using the authorized tools; do not assume any failed action succeeded. "
        f"Total tool retries used: {used}/{limit}; {limit - used} remaining.",
        used, False,
    )

# Transport retries are bounded here rather than at the graph-node level, so a
# transient provider outage never re-runs stage side effects or spends a new turn.
LLM_REQUEST_MAX_RETRIES = 10
LLM_REQUEST_RETRY_INITIAL_SECONDS = 5
LLM_REQUEST_RETRY_MAX_SECONDS = 60
LLM_RATE_LIMIT_RETRY_INITIAL_SECONDS = 60
LLM_RATE_LIMIT_RETRY_MAX_SECONDS = 300
# A reply cut off at the output budget is a provider-side event, not a design
# decision, and its partial output is never executed. Measured on
# emb19-vivado-sweep-r3-main: the same request body completes on one attempt and
# overruns on the next (Qwen, reasoning effort high, 6/7 replays completed), so
# the same round is asked again instead of failing the whole stage. Bounded so a
# model that always overruns still fails instead of burning the round budget.
LLM_ROUND_RECOVERY_LIMIT = 3
LLM_ROUND_RECOVERY_REASONS = frozenset({"max_output_tokens", "max_tokens"})
LLM_ROUND_RECOVERY_NUDGE = (
    "Your previous reply was cut off at the output limit and produced no usable "
    "tool call. Keep this turn small: reason briefly, then either issue one tool "
    "call that moves the work forward or submit the stage deliverable. Do not "
    "restate analysis you already completed."
)
# Injected before the forced final turn so the model stops exploring and emits
# the deliverable instead of narrating what it would read next. The rung passes
# its own deliverable description (a patch block, an analysis mapping, ...).
DEFAULT_TOOL_DELIVERABLE = (
    "the EDIT_BEGIN/SEARCH/REPLACE, FILE_BEGIN/FILE_END, or "
    "PATCH_BEGIN/PATCH_END block required by the delivery protocol"
)
TOOL_BUDGET_REMINDER = (
    "Tool budget exhausted. Do not call any more tools and do not describe what "
    "you would read next. Reply now with the final deliverable only: "
)


def tool_budget_reminder(deliverable: str = "") -> str:
    return TOOL_BUDGET_REMINDER + (deliverable or DEFAULT_TOOL_DELIVERABLE) + "."


def _request_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status
    if isinstance(status, str) and status.isdigit():
        return int(status)
    # Some OpenAI-compatible gateways report a streaming failure as a generic
    # APIError with text such as "upstream error: 429" and no status_code field.
    match = re.search(
        r"(?:^|[^0-9])(?:upstream[ ]+error|stream[ ]+error|rate[ ]+limit(?:[ ]+error)?|"
        r"HTTP(?:[ ]+status)?|status(?:_code)?)"
        r"[ ]*[:=]?[ ]*(408|409|425|429|5[0-9][0-9])(?:$|[^0-9])",
        str(exc), re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


def _provider_error_fields(exc: Exception) -> dict[str, Any]:
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    if not isinstance(body, dict):
        return {}
    # Never serialize the whole error body: it may echo headers or the request.
    return {key: body[key] for key in ("message", "code", "type", "param")
            if isinstance(body.get(key), (str, int))}


def _request_error_text(exc: Exception) -> str:
    return " ".join([str(exc), *(str(v) for v in _provider_error_fields(exc).values())])


def _is_rate_limit_error(exc: Exception) -> bool:
    text = _request_error_text(exc)
    # A depleted account is not a transient throughput limit, even with HTTP 429.
    if re.search(r"insufficient_quota|billing_hard_limit_reached|"
                 r"exceeded your current quota", text, re.IGNORECASE):
        return False
    status = _request_status_code(exc)
    if status is not None:
        return status == 429
    # Azure/LiteLLM gateways can emit this inside SSE without an HTTP status.
    return bool(re.search(
        r"\brate_limit_exceeded\b|\btoo many requests\b|"
        r"\bexceeded (?:the )?(?:token |request )?rate limit\b|"
        r"\brate limit (?:is )?(?:exceeded|reached)\b", text, re.IGNORECASE))


def _is_retryable_request_error(exc: Exception) -> bool:
    """Retry transient transport/throughput failures, never arbitrary input 400s."""
    if isinstance(exc, ResponseTerminalError):
        # A terminal response (including a stream that ended without its last
        # event) is never silently re-sent here: it may already have spent a
        # large output budget. Tool loops recover it at round level instead,
        # where the number of re-asks is bounded and visible.
        return False
    text = _request_error_text(exc)
    if re.search(r"insufficient_quota|billing_hard_limit_reached|"
                 r"exceeded your current quota", text, re.IGNORECASE):
        return False
    if _is_rate_limit_error(exc):
        return True
    status = _request_status_code(exc)
    if status is not None:
        return status in {408, 409, 425} or 500 <= status <= 599
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    # Recognize stable SDK/httpx class names without a hard SDK dependency.
    if type(exc).__name__ in {
        "APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout",
        "ReadTimeout", "WriteTimeout", "PoolTimeout", "ReadError", "WriteError",
        "RemoteProtocolError", "ChunkedEncodingError", "TransferEncodingError",
    }:
        return True
    # A gateway can wrap its own truncated upstream response in a generic APIError.
    # Do not mistake TransferEncodingError's internal '400' for invalid user input.
    # Only wording that names a transport failure qualifies: a bare "upstream
    # error" can still be this adapter's own 400 for invalid input.
    return bool(re.search(
        r"\bTransferEncodingError\b|\bResponse payload is not completed\b|"
        r"Not enough data to satisfy transfer length header|"
        r"peer closed connection without sending complete message body|"
        # Mid-stream failures raised by this adapter (a failed SSE terminal
        # event) and the usual reverse-proxy wording for the same thing.
        r"\bresponses stream error\b|"
        r"\b(?:bad gateway|gateway time ?out|service (?:temporarily )?unavailable)\b|"
        r"\boverloaded\b|\bconnection (?:reset|aborted|closed)\b",
        text, re.IGNORECASE))


def _request_retry_delay(retry_index: int, exc: Exception | None = None) -> float:
    """Bounded backoff; throughput limits wait longer than transport failures."""
    rate_limited = exc is not None and _is_rate_limit_error(exc)
    initial = (LLM_RATE_LIMIT_RETRY_INITIAL_SECONDS if rate_limited
               else LLM_REQUEST_RETRY_INITIAL_SECONDS)
    cap = (LLM_RATE_LIMIT_RETRY_MAX_SECONDS if rate_limited
           else LLM_REQUEST_RETRY_MAX_SECONDS)
    delay = min(initial * (2 ** retry_index), cap)
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is not None:
        from email.utils import parsedate_to_datetime
        import math
        # HTTP-date, seconds, and Azure's millisecond variant; never trust a
        # gateway to impose an unbounded or non-finite sleep.
        for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
            value = headers.get(name) or headers.get(name.title())
            if value is None:
                continue
            try:
                hint = float(value) * scale
            except (TypeError, ValueError):
                try:
                    hint = parsedate_to_datetime(str(value)).timestamp() - time.time()
                except (TypeError, ValueError, OverflowError):
                    continue
            if math.isfinite(hint) and hint > 0:
                delay = max(delay, min(hint, LLM_RATE_LIMIT_RETRY_MAX_SECONDS))
    return delay


def _safe_error_text(value: Any, api_key: str | None = None) -> str:
    text = str(value)
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", text)
    text = re.sub(r"\b(Bearer|Basic)\s+[^\s,\"']+", r"\1 [REDACTED]", text, flags=re.IGNORECASE)
    text = re.sub(r"(\b(?:set-cookie|cookie)\s*:\s*)[^\r\n]+",
                  r"\1[REDACTED]", text, flags=re.IGNORECASE)
    text = re.sub(
        r"(\b(?:api[_-]?key|authorization|access_token|refresh_token|api_token|"
        r"password|client_secret|cookies?|session_id)[\"']?\s*[:=]\s*)"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s,\"'&}]+)",
        r"\1[REDACTED]", text, flags=re.IGNORECASE)
    return text[:2048]


def _request_error_details(exc: Exception, api_key: str | None = None) -> dict[str, Any]:
    retryable = _is_retryable_request_error(exc)
    error: dict[str, Any] = {
        "type": type(exc).__name__, "message": _safe_error_text(exc, api_key),
        "retryable": retryable,
        "error_kind": "rate_limit" if _is_rate_limit_error(exc) else (
            "transient" if retryable else "request_error"),
    }
    status = _request_status_code(exc)
    if status is not None:
        error["status_code"] = status
    if isinstance(exc, IncompleteResponseError):
        error.update(response_status=exc.status, incomplete_reason=exc.reason, usage=exc.usage)
    for key, value in _provider_error_fields(exc).items():
        error[f"provider_{key}"] = _safe_error_text(value, api_key)
    request_id = getattr(exc, "request_id", None)
    if request_id:
        error["provider_request_id"] = _safe_error_text(request_id, api_key)
    return error


def _wait_request_retry(delay: float, exc: Exception, retry_index: int) -> None:
    processes.check_cancelled()
    kind = "rate limit" if _is_rate_limit_error(exc) else "transient upstream error"
    _emit_notice("llm.request_retry",
                 f"{kind}; retry {retry_index + 1}/{LLM_REQUEST_MAX_RETRIES} "
                 f"on the same endpoint in {delay:g}s",
                 retry_number=retry_index + 1, retry_delay_seconds=delay)
    token = processes.current_token()
    if token is None:
        time.sleep(delay)
    else:
        token.event.wait(delay)
    processes.check_cancelled()


def _responses_stream_error(event: Any) -> str:
    detail = getattr(event, "error", None)
    if detail is None:
        detail = getattr(getattr(event, "response", None), "error", None)
    if isinstance(detail, dict):
        code, message = detail.get("code"), detail.get("message")
    else:
        code = getattr(detail, "code", None) or getattr(event, "code", None)
        message = getattr(detail, "message", None) or getattr(event, "message", None)
    if isinstance(detail, str):
        message = detail
    return ": ".join(str(v) for v in (code, message) if v) or str(event.type)


def _close_stream(stream) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass  # cleanup must not replace the provider failure (or completion)


# A gateway may refuse the streaming options themselves. ``\bstream`` excludes
# the very common "upstream error: <4xx/5xx>" wording, which is a different
# failure: retrying it without stream= only spends a second rejected request.
_STREAM_TOKEN = re.compile(r"\bstream(?:_options|ing)?\b", re.IGNORECASE)
_STREAM_REFUSAL = re.compile(
    r"\b(?:not\s+support(?:ed|s)?|unsupported|not\s+allowed|not\s+permitted|"
    r"unknown|unrecognized|invalid|reject(?:ed|s)?)\b",
    re.IGNORECASE,
)


def _streaming_unsupported(exc: Exception) -> bool:
    """True only when the error says the *streaming* request shape was refused."""
    text = str(exc)
    return bool(_STREAM_TOKEN.search(text) and _STREAM_REFUSAL.search(text))


# Endpoints whose model group has no Responses route ("Not Found", or a model
# that only serves chat completions). Remembered per process so every later
# stage does not pay the same rejected probe before falling back.
_RESPONSES_ROUTE_MISSING: set[tuple[str, str]] = set()
_ROUTE_MISSING_TEXT = re.compile(
    r"\b(?:not\s+found|no\s+route|does\s+not\s+exist|only\s+supports?\s+chat|"
    r"supports?\s+chat\s+completions?)\b",
    re.IGNORECASE,
)


def _responses_route_missing(exc: Exception) -> bool:
    """True when the endpoint says Responses is not served for this model."""
    if _request_status_code(exc) in {404, 405}:
        return True
    return bool(_ROUTE_MISSING_TEXT.search(str(exc)))


def looks_like_tool_intent(text: str) -> bool:
    """True when a short answer only announces reading a file (no deliverable).

    A degraded tools call, a gateway that drops tool_calls, or a model that
    narrates its plan can leave this as the whole response. It must not be
    mistaken for a finished design.
    """
    body = (text or "").strip()
    if not body or len(body) > 2000:
        return False
    return bool(
        re.search(
            r"\b(?:let me|i'?ll|i will|i need to|i'?m going to|first,? i(?:'?ll| will)?)\b"
            r"[^.\n]{0,100}?"
            r"\b(?:read|examine|inspect|look at|look into|check|open|review|explore|"
            r"verify|confirm|understand|trace|study|consult|grep|search|find|gather|"
            r"determine)\b",
            body,
            re.IGNORECASE,
        )
    )


# Sent when the model announced a read but emitted no tool call, so it can retry
# while its tool budget is still available instead of the rung failing.
TOOL_INTENT_NUDGE = (
    "You announced that you would inspect or verify something, but your reply "
    "contained no tool call and no final deliverable. Do one of these now:\n"
    "- call the tool you intended (one call is enough to start), or\n"
    "- if the context above is already sufficient, emit the final deliverable "
    "immediately.\n"
    "Do not reply with another description of what you plan to read."
)

# Sent when a 200 response carried no content and no tool call. Retried once,
# because that is a transport-level failure rather than an answer.
EMPTY_ANSWER_NUDGE = (
    "Your previous reply was empty: it contained no text and no tool call. "
    "Answer now — call the tool you need, or emit the final deliverable."
)

# Sent when a rung that requires a delivery block got none while tools were
# still available.
DELIVERABLE_NUDGE = (
    "Your reply contained no final deliverable. Emit it now: an "
    "EDIT_BEGIN/SEARCH/REPLACE block, a FILE_BEGIN/FILE_END block, or a "
    "PATCH_BEGIN/PATCH_END diff. If you still need to inspect a file first, call "
    "the tool now; otherwise answer from the context already shown."
)

# Usage ledger: each LLM call appends a dict of its token counts, tagged with
# the stage that was active when the call was made.
_USAGE_LOG: list[dict[str, int]] = []
_CURRENT_STAGE = ""

# Token streaming is on by default: it lets the CLI show live output-token
# progress and, because the read timeout then applies per chunk instead of to
# the whole body, a slow long generation no longer trips the request timeout.
DEFAULT_STREAM = True
# How often a streaming call reports progress to the callback (seconds).
_STREAM_EMIT_INTERVAL = 0.25
# A stream callback receives {"stage", "phase", "chars", "tokens", "elapsed"}.
_STREAM_CALLBACK: "Callable[[dict[str, Any]], None] | None" = None
# A notice callback receives {"kind", "message", ...} for one-line CLI reminders.
_NOTICE_CALLBACK: "Callable[[dict[str, Any]], None] | None" = None
# Rough live token estimate for the progress line (the exact count arrives with
# the provider's final usage chunk).
_CHARS_PER_TOKEN = 4


def set_stream_callback(callback: "Callable[[dict[str, Any]], None] | None") -> None:
    """Install the process-wide streaming progress sink (None disables it)."""
    global _STREAM_CALLBACK
    _STREAM_CALLBACK = callback


def _emit_stream(
    stage: str, phase: str, chars: int, thinking_chars: int = 0, **extra: Any
) -> None:
    callback = _STREAM_CALLBACK
    if callback is None:
        return
    try:
        callback(
            {
                "stage": stage,
                "phase": phase,
                "chars": int(chars),
                "tokens": int(chars) // _CHARS_PER_TOKEN,
                "thinking_chars": int(thinking_chars),
                "thinking_tokens": int(thinking_chars) // _CHARS_PER_TOKEN,
                **extra,
            }
        )
    except Exception:  # pragma: no cover - progress must never break a call
        pass


def set_notice_callback(callback: "Callable[[dict[str, Any]], None] | None") -> None:
    """Install the sink for one-line operator notices (None disables it).

    Notices are things an operator must not have to dig through artifacts to
    learn — today context compaction and a nearly full context window. Like the
    stream callback, the sink is process-wide and installed by the CLI; library
    callers and tests leave it unset, so nothing writes to stdout by accident.
    """
    global _NOTICE_CALLBACK
    _NOTICE_CALLBACK = callback


def _emit_notice(kind: str, message: str, **extra: Any) -> None:
    callback = _NOTICE_CALLBACK
    if callback is None:
        return
    try:
        callback({"kind": kind, "message": message, **extra})
    except Exception:  # pragma: no cover - a notice must never break a call
        pass


def _tokens_label(tokens: Any) -> str:
    """Compact token count for a log line (121k rather than 121043)."""
    try:
        value = int(tokens)
    except (TypeError, ValueError):
        return "?"
    return f"{value // 1000}k" if value >= 1000 else str(value)


@dataclass
class LlmResult:
    text: str
    used_llm: bool
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int | None = None
    # Reasoning/thinking text, kept out of ``text`` so artifact parsers never
    # see it. Persisted separately for auditability.
    reasoning: str = ""
    # Observability: what was sent and whether the provider returned reasoning.
    model: str = ""
    api_mode_used: str = ""
    finish_reason: str = ""
    reasoning_source: str = ""
    extra_keys: tuple[str, ...] = ()
    # Tool-calling transcript for a bounded agent loop (see complete_with_tools).
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_rounds: int = 0
    # Rounds re-asked because the provider cut the reply off at its output
    # budget. Counted so a run can report that the reply needed another ask
    # instead of failing the stage (see LLM_ROUND_RECOVERY_LIMIT).
    round_recoveries: int = 0
    # Set when a requested tool loop could not run and the call degraded to a
    # plain completion, so the rung knows the model was left without tools.
    degraded_reason: str = ""
    # Set when ``api_mode: auto`` used chat because responses was unavailable
    # (for example the gateway has no /responses route for the model). This
    # explains "no thinking captured" for such a call.
    fallback_reason: str = ""
    # Set when the request itself failed (timeout, gateway error) and the graph
    # degraded to the fallback. This is an environment failure, never a design
    # defect, so a rung can report it without blaming the artifact.
    transport_error: str = ""
    # Set when context compaction replaced completed tool batches before this
    # call was sent. Reported so the stage line can show that the transcript the
    # model saw is shorter than the run's history (and why).
    context_compaction: dict[str, Any] = field(default_factory=dict)
    # Structured declaration from an accepted native implementation submit only.
    accepted_submit: dict[str, Any] | None = None


# --- Reasoning / thinking handling -----------------------------------------
# Reasoning models sometimes inline their chain of thought in ``content`` (for
# example QwQ/DeepSeek style ``...`` or ``<thinking>`` blocks). Those
# must never reach the YAML/JSON/SEARCH parsers.

_REASONING_TAGS = r"(?:think|thinking|reasoning|thought)"
_REASONING_PAIRED = (
    # <think>...</think>, <thinking>...</thinking>, <reasoning>...</reasoning>, ...
    re.compile(
        rf"<\s*{_REASONING_TAGS}\s*>(.*?)<\s*/\s*{_REASONING_TAGS}\s*>",
        re.IGNORECASE | re.DOTALL,
    ),
    # DeepSeek-R1 / QwQ style: literal  thinking...<｜end▁of▁thinking｜> without angle brackets.
    re.compile(r"<think\s*>(.*?)</think\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(rf"```\s*{_REASONING_TAGS}\s*\n(.*?)```", re.IGNORECASE | re.DOTALL),
    re.compile(rf"~~~\s*{_REASONING_TAGS}\s*\n(.*?)~~~", re.IGNORECASE | re.DOTALL),
)
_REASONING_UNCLOSED = re.compile(
    rf"<\s*{_REASONING_TAGS}\s*>(.*)$", re.IGNORECASE | re.DOTALL
)


def split_reasoning(text: str) -> tuple[str, str]:
    """Return (answer_text, reasoning_text) with inline thinking removed.

    Handles paired ``<thinking>...</thinking>`` tags (also think/reasoning/
    thought), fenced ``thinking`` blocks, and an unclosed opening tag whose
    remainder is treated as reasoning (the common "model was cut off" shape).
    """
    if not text:
        return text, ""
    parts: list[str] = []

    def _capture(match: "re.Match[str]") -> str:
        body = (match.group(1) or "").strip()
        if body:
            parts.append(body)
        return "\n"

    cleaned = text
    for pattern in _REASONING_PAIRED:
        cleaned = pattern.sub(_capture, cleaned)
    unclosed = _REASONING_UNCLOSED.search(cleaned)
    if unclosed:
        body = (unclosed.group(1) or "").strip()
        if body:
            parts.append(body)
        cleaned = cleaned[: unclosed.start()]
    return cleaned.strip("\n"), "\n\n".join(parts).strip()


def clean_llm_text(result: LlmResult) -> LlmResult:
    """Move any inline reasoning out of ``result.text``.

    Idempotent, so the client and the graph can both call it. API-level
    reasoning fields are merged with inline blocks.
    """
    text, inline = split_reasoning(getattr(result, "text", "") or "")
    if not inline:
        return result
    reasoning = "\n\n".join(
        part for part in (getattr(result, "reasoning", "") or "", inline) if part
    ).strip()
    if is_dataclass(result) and not isinstance(result, type):
        return replace(result, text=text, reasoning=reasoning)
    # Duck-typed result (test doubles / other adapters): annotate in place.
    try:
        result.text = text
        result.reasoning = reasoning
        return result
    except Exception:  # pragma: no cover - immutable foreign result
        return LlmResult(
            text,
            used_llm=bool(getattr(result, "used_llm", False)),
            input_tokens=int(getattr(result, "input_tokens", 0) or 0),
            output_tokens=int(getattr(result, "output_tokens", 0) or 0),
            total_tokens=int(getattr(result, "total_tokens", 0) or 0),
            reasoning=reasoning,
        )


def set_stage(stage: str) -> None:
    global _CURRENT_STAGE
    _CURRENT_STAGE = stage or ""


def current_stage() -> str:
    return _CURRENT_STAGE


def reset_usage_log() -> None:
    _USAGE_LOG.clear()


def record_usage(
    stage: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    cached_input_tokens: int | None = None,
) -> None:
    _USAGE_LOG.append(
        {
            "stage": stage,
            "input": int(input_tokens or 0),
            "output": int(output_tokens or 0),
            "total": int(total_tokens or 0),
            "cached_input": None if cached_input_tokens is None else int(cached_input_tokens),
        }
    )


def usage_totals() -> dict[str, int]:
    """Cumulative token usage across all recorded calls."""
    return {
        "calls": len(_USAGE_LOG),
        "input": sum(entry["input"] for entry in _USAGE_LOG),
        "output": sum(entry["output"] for entry in _USAGE_LOG),
        "total": sum(entry["total"] for entry in _USAGE_LOG),
        "cached_input": sum(entry["cached_input"] or 0 for entry in _USAGE_LOG),
        "cached_usage_reported": sum(entry["cached_input"] is not None for entry in _USAGE_LOG),
    }


def stage_usage(stage: str) -> dict[str, int]:
    matched = [entry for entry in _USAGE_LOG if entry.get("stage") == stage]
    return {
        "calls": len(matched),
        "input": sum(entry["input"] for entry in matched),
        "output": sum(entry["output"] for entry in matched),
        "total": sum(entry["total"] for entry in matched),
        "cached_input": sum(entry["cached_input"] or 0 for entry in matched),
        "cached_usage_reported": sum(entry["cached_input"] is not None for entry in matched),
    }


def usage_by_stage() -> dict[str, dict[str, int]]:
    """Per-stage usage in first-seen stage order.

    This is what makes a big-input stage visible: every request is attributed
    to the node that made it (``set_stage``), so callers can report where the
    input tokens actually went instead of only a run total.
    """
    stages: dict[str, dict[str, int]] = {}
    for entry in _USAGE_LOG:
        name = str(entry.get("stage") or "(unset)")
        bucket = stages.setdefault(name, {"calls": 0, "input": 0, "output": 0, "total": 0,
                                          "cached_input": 0, "cached_usage_reported": 0})
        bucket["calls"] += 1
        bucket["input"] += int(entry.get("input") or 0)
        bucket["output"] += int(entry.get("output") or 0)
        bucket["total"] += int(entry.get("total") or 0)
        bucket["cached_input"] += int(entry.get("cached_input") or 0)
        bucket["cached_usage_reported"] += entry.get("cached_input") is not None
    return stages


def _read(value, *keys):
    """Read ``value`` as a pydantic model or dict, trying ``keys`` in order."""
    if isinstance(value, dict):
        for key in keys:
            if key in value and value[key] is not None:
                return value[key]
        return 0
    for key in keys:
        candidate = getattr(value, key, None)
        if candidate is not None:
            return candidate
    return 0


def _extract_usage(response, kind: str) -> tuple[int, int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0
    if kind == "responses":
        inp = int(_read(usage, "input_tokens", "input") or 0)
        out = int(_read(usage, "output_tokens", "output") or 0)
    else:
        inp = int(_read(usage, "prompt_tokens") or 0)
        out = int(_read(usage, "completion_tokens") or 0)
    total = int(_read(usage, "total_tokens", "total") or 0)
    if not total:
        total = inp + out
    return inp, out, total


def _cached_usage(usage: Any, kind: str) -> int | None:
    if usage is None:
        return None
    details = _read(usage, "input_tokens_details" if kind == "responses" else "prompt_tokens_details")
    if not details:
        return None
    cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", None)
    return int(cached) if cached is not None and cached != "" else None


def _scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        for key in ("text", "content", "value", "summary"):
            text = _scalar_text(value.get(key))
            if text:
                return text
        return ""
    for key in ("text", "content"):
        text = _scalar_text(getattr(value, key, None))
        if text:
            return text
    return ""


def _reasoning_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts = [_scalar_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    return _scalar_text(value)


def _object_value(value: Any, key: str) -> Any:
    """Read a field from a dict, SDK model, or its preserved extra fields."""
    if isinstance(value, dict):
        return value.get(key)
    candidate = getattr(value, key, None)
    if candidate is not None:
        return candidate
    extra = getattr(value, "model_extra", None)
    return extra.get(key) if isinstance(extra, dict) else None


def _reasoning_token_usage(usage: Any) -> int | None:
    details = _object_value(usage, "completion_tokens_details")
    value = _object_value(details, "reasoning_tokens")
    if value is None:
        # Responses reports the same count under output_tokens_details.
        details = _object_value(usage, "output_tokens_details")
        value = _object_value(details, "reasoning_tokens")
    return int(value) if value is not None else None


# Chat-completions reasoning carriers used by OpenAI-compatible gateways.
# ``reasoning_items`` is a list some gateways use when ``reasoning_content`` is
# empty, so both are read.
_CHAT_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking", "reasoning_items")


def _chat_message_keys(message: Any) -> tuple[str, ...]:
    keys: list[str] = []
    for key in _CHAT_REASONING_FIELDS:
        if getattr(message, key, None) is not None:
            keys.append(key)
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        keys.extend(str(key) for key in extra.keys())
    return tuple(dict.fromkeys(keys))


def _responses_item_types(response: Any) -> tuple[str, ...]:
    types = [
        str(getattr(item, "type", "") or "")
        for item in getattr(response, "output", None) or []
    ]
    return tuple(dict.fromkeys(item_type for item_type in types if item_type))


def _extract_responses_reasoning(response: Any) -> tuple[str, str]:
    """(reasoning text, source) from an OpenAI Responses API result."""
    parts: list[str] = []
    found = False
    for item in getattr(response, "output", None) or []:
        if str(getattr(item, "type", "") or "") != "reasoning":
            continue
        found = True
        for summary in getattr(item, "summary", None) or []:
            parts.append(_scalar_text(summary))
        for content in getattr(item, "content", None) or []:
            parts.append(_scalar_text(content))
    text = "\n".join(part for part in parts if part).strip()
    return text, ("responses.output.reasoning" if found else "")


def _extract_chat_reasoning(message: Any) -> tuple[str, str]:
    """(reasoning text, source) from an OpenAI-compatible chat message."""
    for key in _CHAT_REASONING_FIELDS:
        text = _reasoning_value(getattr(message, key, None))
        if text:
            return text, f"message.{key}"
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        for key in _CHAT_REASONING_FIELDS:
            text = _reasoning_value(extra.get(key))
            if text:
                return text, f"model_extra.{key}"
    # litellm-backed gateways may expose the provider reasoning only under
    # provider_specific_fields.reasoning (and set it to None when there is none).
    containers = [getattr(message, "provider_specific_fields", None)]
    if isinstance(extra, dict):
        containers.append(extra.get("provider_specific_fields"))
    for container in containers:
        if isinstance(container, dict):
            text = _reasoning_value(container.get("reasoning"))
            if text:
                return text, "provider_specific_fields.reasoning"
    return "", ""


def _reasoning_source(api_source: str, inline_reasoning: str) -> str:
    if api_source:
        return api_source
    return "inline" if inline_reasoning else ""


def _merge_reasoning(api_reasoning: str, inline_reasoning: str) -> str:
    return "\n\n".join(
        part for part in (api_reasoning or "", inline_reasoning or "") if part
    ).strip()


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _assistant_text_message(message: Any, content: str) -> dict[str, Any]:
    """Build an assistant transcript turn without dropping provider reasoning."""
    result = {"role": "assistant", "content": content}
    reasoning_content = _object_value(message, "reasoning_content")
    if reasoning_content is not None:
        result["reasoning_content"] = reasoning_content
    return result


def _normalized_tool_calls(message: Any) -> list[dict[str, str]]:
    """Validate model calls before execution or insertion into wire history.

    Malformed calls remain in the audit, but must never create incomplete
    function_call/output pairs that make the next request fail preflight.
    """
    calls = []
    seen = set()
    for call in _object_value(message, "tool_calls") or []:
        function = _object_value(call, "function")
        call_id = str(_object_value(call, "id") or "").strip()
        name = str(_object_value(function, "name") or "").strip()
        raw = _object_value(function, "arguments")
        arguments = json.dumps(raw) if isinstance(raw, dict) else str(raw or "{}")
        errors = []
        if not call_id or not name:
            errors.append("id and name are required")
        if call_id in seen:
            errors.append("duplicate tool call id")
        seen.add(call_id)
        try:
            if not isinstance(json.loads(arguments), dict):
                errors.append("arguments must be a JSON object")
        except (TypeError, ValueError):
            errors.append("arguments must be valid JSON")
        item = {"id": call_id, "name": name, "arguments": arguments}
        if errors:
            item["error"] = "usage error: malformed tool call: " + "; ".join(errors)
        calls.append(item)
    return calls


def _assistant_tool_message(message: Any, calls=None) -> dict[str, Any]:
    """Keep only valid call/result pairs; malformed calls get user feedback."""
    calls = _normalized_tool_calls(message) if calls is None else calls
    result = _assistant_text_message(message, _object_value(message, "content"))
    valid = [{"id": call["id"], "type": "function", "function": {
        "name": call["name"], "arguments": call["arguments"]}}
        for call in calls if not call.get("error")]
    if valid:
        result["tool_calls"] = valid
    return result

@dataclass
class _ChatRound:
    """One chat completion, however it was obtained (streamed or not)."""

    text: str
    reasoning: str
    reasoning_source: str
    finish_reason: str
    extra_keys: tuple[str, ...]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    message: Any
    cached_input_tokens: int | None = None
    fallback_reason: str = ""
    reasoning_tokens: int | None = None


def _usage_counts(usage: Any, kind: str) -> tuple[int, int, int]:
    return _extract_usage(SimpleNamespace(usage=usage), kind)


def _chat_round_from_response(response: Any) -> "_ChatRound":
    choice = response.choices[0]
    message = choice.message
    text, inline = split_reasoning(getattr(message, "content", "") or "")
    api_reasoning, api_source = _extract_chat_reasoning(message)
    inp, out, total = _extract_usage(response, "chat")
    return _ChatRound(
        text=text,
        reasoning=_merge_reasoning(api_reasoning, inline),
        reasoning_source=_reasoning_source(api_source, inline),
        finish_reason=str(getattr(choice, "finish_reason", "") or ""),
        extra_keys=_chat_message_keys(message),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        message=message,
        cached_input_tokens=_cached_usage(getattr(response, "usage", None), "chat"),
    )


def _chat_round_from_stream(stream: Any) -> "_ChatRound":
    """Accumulate streamed chat deltas into a ``_ChatRound``.

    Content, reasoning and tool-call fragments all arrive incrementally; the
    provider's final usage chunk gives the exact token counts.
    """
    stage = current_stage()
    started = time.monotonic()
    _emit_stream(stage, "start", 0)
    content: list[str] = []
    reasoning: list[str] = []
    reasoning_content: list[str] = []
    observed_reasoning_keys: set[str] = set()
    reasoning_source = ""
    reasoning_field = ""
    calls: dict[int, dict[str, str]] = {}
    usage = None
    finish = ""
    last_emit = started
    for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        for choice in getattr(chunk, "choices", None) or []:
            finish = str(getattr(choice, "finish_reason", "") or finish)
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            piece = _object_value(delta, "content")
            if piece:
                content.append(str(piece))
            for field in _CHAT_REASONING_FIELDS:
                reasoning_piece = _object_value(delta, field)
                if reasoning_piece is None:
                    continue
                observed_reasoning_keys.add(field)
                reasoning_text = _reasoning_value(reasoning_piece)
                if reasoning_text:
                    if not reasoning_field:
                        reasoning_field = field
                        reasoning_source = f"stream.{field}"
                    if field == reasoning_field:
                        reasoning.append(reasoning_text)
                # This is kept byte-for-byte (as decoded text) for DeepSeek's
                # required multi-turn tool transcript, not normalized for UI.
                if field == "reasoning_content" and isinstance(reasoning_piece, str):
                    reasoning_content.append(reasoning_piece)
            provider_fields = _object_value(delta, "provider_specific_fields")
            provider_reasoning = (
                provider_fields.get("reasoning") if isinstance(provider_fields, dict) else None
            )
            if provider_reasoning is not None:
                observed_reasoning_keys.add("provider_specific_fields.reasoning")
                provider_text = _reasoning_value(provider_reasoning)
                if provider_text:
                    if not reasoning_field:
                        reasoning_field = "provider_specific_fields.reasoning"
                        reasoning_source = "stream.provider_specific_fields.reasoning"
                    if reasoning_field == "provider_specific_fields.reasoning":
                        reasoning.append(provider_text)
            for call in getattr(delta, "tool_calls", None) or []:
                index = int(getattr(call, "index", 0) or 0)
                slot = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if getattr(call, "id", None):
                    slot["id"] = str(call.id)
                function = getattr(call, "function", None)
                if function is not None:
                    if getattr(function, "name", None):
                        slot["name"] += str(function.name)
                    if getattr(function, "arguments", None):
                        slot["arguments"] += str(function.arguments)
        now = time.monotonic()
        if now - last_emit >= _STREAM_EMIT_INTERVAL:
            last_emit = now
            _emit_stream(
                stage,
                "content",
                len("".join(content)),
                thinking_chars=len("".join(reasoning)),
            )
    text = "".join(content)
    # Streamed deltas are fragments of one string: concatenate, do not join.
    reasoning_raw = "".join(reasoning)
    thinking = reasoning_raw.strip()
    thinking_content_raw = "".join(reasoning_content)
    tool_calls = [
        SimpleNamespace(
            id=slot["id"] or f"call_{index}",
            type="function",
            function=SimpleNamespace(name=slot["name"], arguments=slot["arguments"] or "{}"),
        )
        for index, slot in sorted(calls.items())
    ]
    message = SimpleNamespace(
        content=text or None,
        tool_calls=tool_calls or None,
        reasoning_content=thinking_content_raw if "reasoning_content" in observed_reasoning_keys else None,
    )
    clean_text, inline = split_reasoning(text)
    api_source = reasoning_source if thinking else ""
    inp, out, total = _usage_counts(usage, "chat")
    response_keys = ("stream",) + tuple(sorted(observed_reasoning_keys))
    return _ChatRound(
        text=clean_text,
        reasoning=_merge_reasoning(thinking, inline),
        reasoning_source=_reasoning_source(api_source, inline),
        finish_reason=finish,
        extra_keys=response_keys,
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        message=message,
        cached_input_tokens=_cached_usage(usage, "chat"),
        reasoning_tokens=_reasoning_token_usage(usage),
    )


def _message_text(content: Any) -> str:
    """Flatten a transcript message's content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(_scalar_text(part) for part in content)
    return str(content)


def _responses_items(messages: Any) -> list[dict[str, Any]]:
    """Translate the internal chat-format transcript into Responses input items.

    The framework keeps exactly one transcript shape — assistant ``tool_calls``
    plus ``role="tool"`` results — because budget compaction, source masking and
    the request audit all operate on it. The Responses endpoint rejects that
    shape (``Unknown parameter: 'input[N].tool_calls'``), so the wire form is
    built here: assistant tool calls become native ``function_call`` items and
    tool results become ``function_call_output`` items. Rotation is one-way; the
    caller's messages are never mutated.
    """
    items: list[dict[str, Any]] = []
    for index, message in enumerate(messages or []):
        if not isinstance(message, dict):
            raise context_budget.ContextBudgetError(f"message {index} is not an object")
        role = str(message.get("role") or "")
        if role in {"system", "developer", "user"}:
            entry: dict[str, Any] = {"role": role, "content": _message_text(message.get("content"))}
            # Chat-style name/priority hints are not part of the item schema.
            if entry["content"]:
                items.append(entry)
        elif role == "assistant":
            text = _message_text(message.get("content"))
            if text:
                items.append({"role": "assistant", "content": text})
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    raise context_budget.ContextBudgetError(f"invalid tool call at message {index}")
                function = call.get("function") or {}
                call_id = str(call.get("id") or "")
                name = str(function.get("name") or "")
                if not call_id or not name:
                    raise context_budget.ContextBudgetError(
                        f"incomplete tool call at message {index}: id and name are required")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": str(function.get("arguments") or "{}"),
                    }
                )
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if not call_id:
                raise context_budget.ContextBudgetError(f"orphan tool result at message {index}")
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _message_text(message.get("content")),
                }
            )
        else:
            raise context_budget.ContextBudgetError(
                f"unsupported message role at message {index}: {role or '(none)'}")
    return items


def _responses_tools(tools: Any) -> list[dict[str, Any]]:
    """Translate chat-format tool schemas into Responses tool definitions.

    The two endpoints use different shapes: chat nests the function under
    ``function``, while Responses wants ``{"type": "function", "name",
    "description", "parameters"}``. Sending the chat shape to ``/responses`` is
    rejected with HTTP 400 ("FunctionTool name: Field required") by providers
    that validate strictly, even though some gateways normalize it.
    """
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "function" not in tool:
            converted.append(dict(tool))  # not a chat function tool
            continue
        function = tool.get("function") or {}
        entry: dict[str, Any] = {"type": "function", "name": str(function.get("name") or "")}
        if function.get("description"):
            entry["description"] = function["description"]
        if function.get("parameters") is not None:
            entry["parameters"] = function["parameters"]
        if function.get("strict") is not None:
            entry["strict"] = function["strict"]
        converted.append(entry)
    return converted


def _responses_function_calls(output_items: Any) -> list[Any]:
    """Tool calls from a Responses ``output`` list, in emission order."""
    calls = []
    for item in output_items or []:
        if str(getattr(item, "type", "") or "") != "function_call":
            continue
        calls.append(
            SimpleNamespace(
                id=str(getattr(item, "call_id", "") or getattr(item, "id", "") or ""),
                type="function",
                function=SimpleNamespace(
                    name=str(getattr(item, "name", "") or ""),
                    arguments=str(getattr(item, "arguments", "") or "{}"),
                ),
            )
        )
    return calls


def _responses_text(output_items: Any) -> str:
    """Answer text from a Responses ``output`` list (``output_text`` parts)."""
    parts: list[str] = []
    for item in output_items or []:
        if str(getattr(item, "type", "") or "") != "message":
            continue
        for content in getattr(item, "content", None) or []:
            if str(getattr(content, "type", "") or "") == "output_text":
                parts.append(_scalar_text(content))
    return "".join(parts)


class ResponseTerminalError(RuntimeError):
    """A response cannot safely be treated as a completed model turn."""


class ResponseStreamEOFError(ResponseTerminalError):
    """A nonempty Responses stream ended without a terminal event."""


class IncompleteResponseError(ResponseTerminalError):
    """Provider declared a response incomplete; never execute its partial output."""

    def __init__(self, reason: str = "unknown", usage: dict | None = None):
        self.status = "incomplete"
        self.reason = reason
        self.usage = usage
        super().__init__(f"Responses status=incomplete reason={reason}")


def note_round_recovery(exc: Exception, *, recovery: int, limit: int, model: str) -> None:
    """Record one re-asked round and tell the operator, never the transcript."""
    request_audit.record_event("round_recovery", {
        "stage": current_stage(), "model": model,
        "reason": getattr(exc, "reason", ""), "usage": getattr(exc, "usage", None),
        "recovery": recovery, "limit": limit, "nudged": recovery == 2,
    })
    _emit_notice(
        "llm.round_recovery",
        f"reply ended incomplete ({getattr(exc, 'reason', '') or 'unknown'}); "
        f"re-asking this round {recovery}/{limit}",
        recovery=recovery, limit=limit,
    )


def _recoverable_round_failure(exc: Exception) -> bool:
    """A round whose reply was cut off can simply be asked again.

    Only failures that executed nothing qualify: the provider stopped at its
    output budget, or the stream ended without a terminal event. A provider
    refusal or a malformed request must still fail the stage.
    """
    if isinstance(exc, ResponseStreamEOFError):
        return True
    if isinstance(exc, IncompleteResponseError):
        return str(getattr(exc, "reason", "") or "") in LLM_ROUND_RECOVERY_REASONS
    return False


def _reject_incomplete(response: Any, *, event_incomplete: bool = False) -> None:
    if event_incomplete or str(getattr(response, "status", "") or "") == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = (details.get("reason") if isinstance(details, dict)
                  else getattr(details, "reason", None))
        # Provider reason is diagnostic only; do not put arbitrary response text in errors.
        reason = str(reason or "unknown")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", reason):
            reason = "unknown"
        raw_usage = getattr(response, "usage", None)
        usage = None
        if raw_usage is not None:
            usage = {}
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                value = raw_usage.get(key) if isinstance(raw_usage, dict) else getattr(raw_usage, key, None)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    usage[key] = value
            if not usage:
                usage = None
            elif len(usage) == 3:
                record_usage(current_stage(), usage["input_tokens"], usage["output_tokens"], usage["total_tokens"])
        raise IncompleteResponseError(reason, usage)


def _responses_round_from_response(response: Any) -> "_ChatRound":
    """Shape a non-streamed Responses result like a chat round."""
    _reject_incomplete(response)
    output_items = getattr(response, "output", None) or []
    text = _responses_text(output_items) or str(getattr(response, "output_text", "") or "")
    calls = _responses_function_calls(output_items)
    api_reasoning, api_source = _extract_responses_reasoning(response)
    inp, out, total = _extract_usage(response, "responses")
    usage = getattr(response, "usage", None)
    message = SimpleNamespace(content=text or None, tool_calls=calls or None, reasoning_content=None)
    return _ChatRound(
        text=text,
        reasoning=api_reasoning,
        reasoning_source=_reasoning_source(api_source, ""),
        finish_reason=str(getattr(response, "status", "") or ""),
        extra_keys=_responses_item_types(response),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        message=message,
        cached_input_tokens=_cached_usage(usage, "responses"),
        reasoning_tokens=_reasoning_token_usage(usage),
    )


def _responses_round_from_stream(stream: Any) -> "_ChatRound":
    """Accumulate a Responses event stream into a ``_ChatRound``.

    Text and reasoning arrive as deltas; a tool call arrives as an
    ``output_item`` plus incremental ``function_call_arguments`` deltas, and its
    complete arguments are normally repeated on ``output_item.done``. Both paths
    are read so a gateway that omits either one still yields a usable call.
    """
    stage = current_stage()
    started = time.monotonic()
    _emit_stream(stage, "start", 0)
    text_parts: list[str] = []
    reason_parts: list[str] = []
    calls: dict[str, dict[str, str]] = {}
    call_order: list[str] = []
    item_to_call: dict[str, str] = {}
    delta_arguments: dict[str, list[str]] = {}
    observed: set[str] = set()
    usage = None
    response = None
    stream_error = ""
    completed = False
    last_emit = started

    def slot(call_id: str, name: str = "") -> dict[str, str]:
        if call_id not in calls:
            calls[call_id] = {"name": name, "arguments": ""}
            call_order.append(call_id)
        elif name and not calls[call_id]["name"]:
            calls[call_id]["name"] = name
        return calls[call_id]

    for event in stream:
        etype = str(getattr(event, "type", "") or "")
        if etype:
            observed.add(etype)
        if etype in ("error", "response.failed"):
            stream_error = _responses_stream_error(event)
        elif etype == "response.output_text.delta":
            piece = getattr(event, "delta", "") or ""
            if piece:
                text_parts.append(str(piece))
        elif etype in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            piece = getattr(event, "delta", "") or ""
            if piece:
                reason_parts.append(str(piece))
        elif etype in ("response.output_item.added", "response.output_item.done"):
            item = getattr(event, "item", None)
            if str(getattr(item, "type", "") or "") == "function_call":
                call_id = str(getattr(item, "call_id", "") or "")
                item_id = str(getattr(item, "id", "") or "")
                if call_id:
                    current = slot(call_id, str(getattr(item, "name", "") or ""))
                    if item_id:
                        item_to_call[item_id] = call_id
                    arguments = str(getattr(item, "arguments", "") or "")
                    if arguments:
                        current["arguments"] = arguments
        elif etype in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            item_id = str(getattr(event, "item_id", "") or "")
            piece = getattr(event, "delta", "") or getattr(event, "arguments", "") or ""
            if item_id and piece:
                delta_arguments.setdefault(item_id, []).append(str(piece))
        elif etype in ("response.completed", "response.done", "response.incomplete"):
            completed = True
            response = getattr(event, "response", None)
            _reject_incomplete(response, event_incomplete=etype == "response.incomplete")
            if response is not None:
                usage = getattr(response, "usage", None) or usage
            else:
                usage = getattr(event, "usage", None) or usage
        now = time.monotonic()
        if now - last_emit >= _STREAM_EMIT_INTERVAL:
            last_emit = now
            _emit_stream(
                stage,
                "content",
                len("".join(text_parts)),
                thinking_chars=len("".join(reason_parts)),
            )

    if stream_error:
        raise RuntimeError(f"responses stream error: {stream_error}")
    if not completed:
        if not any(kind.startswith(("response.output_", "response.function_call_", "response.reasoning_"))
                   for kind in observed):
            # Preserve the empty-stream compatibility probe.
            raise RuntimeError("responses stream produced no content")
        raise ResponseStreamEOFError("responses stream ended without a terminal event")

    for call_id in call_order:
        current = calls[call_id]
        if current["arguments"]:
            continue
        for item_id, mapped in item_to_call.items():
            if mapped == call_id and item_id in delta_arguments:
                current["arguments"] = "".join(delta_arguments[item_id])
                break
        if not current["arguments"]:
            current["arguments"] = "{}"

    text = "".join(text_parts)
    thinking = "".join(reason_parts).strip()
    tool_calls = [
        SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(
                name=calls[call_id]["name"],
                arguments=calls[call_id]["arguments"],
            ),
        )
        for call_id in call_order
    ]
    message = SimpleNamespace(content=text or None, tool_calls=tool_calls or None,
                              reasoning_content=None)
    inp, out, total = _usage_counts(usage, "responses")
    api_source = "responses.reasoning_summary.delta" if thinking else ""
    return _ChatRound(
        text=text,
        reasoning=thinking,
        reasoning_source=_reasoning_source(api_source, ""),
        finish_reason=str(getattr(response, "status", "") or ""),
        extra_keys=("stream",) + tuple(sorted(observed)),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        message=message,
        cached_input_tokens=_cached_usage(usage, "responses"),
        reasoning_tokens=_reasoning_token_usage(usage),
    )


class OpenAiTextClient:
    """OpenAI-compatible text client.

    ``CFU_AGENT_LLM_API`` selects the endpoint style:

    - ``auto`` (default): try the Responses API, then fall back to chat
      completions if the endpoint does not support it.
    - ``responses``: use ``client.responses.create`` only.
    - ``chat``: use ``client.chat.completions.create`` only.
    """

    def __init__(self, model: str | None = None, config: dict | None = None):
        cfg = config or {}
        self.config_name = cfg.get("name")
        self.model = (
            model
            or cfg.get("model")
            or os.environ.get("CFU_AGENT_MODEL")
            or DEFAULT_MODEL
        )
        self.api_key = cfg.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.base_url = cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL")
        self.temperature = cfg.get("temperature")
        self.timeout = cfg.get("timeout")
        self.window_config = {key: cfg[key] for key in ("context_window_tokens", "output_reserve_tokens")
                              if cfg.get(key) is not None}
        self._window = None
        self._last_budget_metadata: dict[str, Any] = {}
        # Compaction that applied to the most recent round, so a result can
        # report that the model saw a shortened transcript.
        self._last_compaction: dict[str, Any] = {}
        # Rounds re-asked because the provider cut the last reply off at its
        # output budget (see LLM_ROUND_RECOVERY_LIMIT).
        self._last_round_recovery = 0
        # Emit the "nearly full" notice once per climb above 80%, not per round.
        self._context_warned = False
        self._last_request_id: str | None = None
        self._request_attempt = 0
        self._previous_payload: str | None = None
        mode = cfg.get("api_mode") or os.environ.get("CFU_AGENT_LLM_API") or "auto"
        self.api_mode = str(mode).lower() if isinstance(mode, str) else "auto"
        # Endpoint selection for tool rounds: ``auto`` prefers the Responses API
        # and falls back to chat completions once, remembering the reason so a
        # whole stage does not keep paying a rejected request every round.
        self._responses_unsupported = False
        self._responses_fallback_reason = ""
        self._last_round_mode = "chat"
        # Thinking defaults to off: no reasoning parameter is sent unless the
        # config sets "thinking": true or an explicit effort (mirrors
        # resolve_config, so direct client construction behaves the same).
        effort = cfg.get("reasoning_effort")
        thinking_raw = cfg.get("thinking")
        self.thinking = bool(effort) if thinking_raw is None else bool(thinking_raw)
        self.reasoning_effort = (
            str(effort)
            if self.thinking and effort
            else (DEFAULT_REASONING_EFFORT if self.thinking else None)
        )
        body = cfg.get("thinking_body")
        self.thinking_body = dict(body) if isinstance(body, dict) else None
        # OpenAI/Azure reasoning models never expose raw chain-of-thought; the
        # Responses API returns only a summary, and only when it is requested.
        summary = cfg.get("reasoning_summary")
        if summary is None:
            summary = DEFAULT_REASONING_SUMMARY if self.thinking else None
        self.reasoning_summary = str(summary) if summary else None
        # Token streaming: on unless the config/caller disables it.
        stream = cfg.get("stream")
        self.stream = DEFAULT_STREAM if stream is None else bool(stream)

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _context_window(self, sdk) -> context_budget.WindowSpec:
        if self._window is not None:
            return self._window
        key = (self.base_url or "", self.model)
        metadata = request_audit.model_metadata(key)
        if metadata is None:
            metadata = {}
            if not self.window_config.get("context_window_tokens") and hasattr(sdk, "models"):
                request_id = request_audit.record_request(
                    {"model": self.model}, {"stage": current_stage(), "endpoint": "models.retrieve"})
                try:
                    response = sdk.models.retrieve(self.model, timeout=3)
                    raw = response if isinstance(response, dict) else response.model_dump()
                    # Keep only known capacity fields, never arbitrary gateway
                    # metadata, credentials or transport configuration.
                    metadata = {name: raw[name] for name in (
                        "context_window", "context_window_tokens", "context_length",
                        "max_context_tokens", "max_context_length", "max_model_len",
                        "max_position_embeddings") if name in raw}
                    try:
                        # Validate discovery independently of explicit reservation:
                        # an override larger than a valid reported window must fail
                        # closed, not make us discard that window as malformed.
                        context_budget.resolve_window({}, metadata)
                    except context_budget.ContextBudgetError:
                        metadata = {}  # malformed discovery is unknown, not authoritative
                    request_audit.record_result(request_id, result={"model_metadata": metadata})
                except request_audit.RequestAuditError:
                    raise
                except Exception as exc:
                    request_audit.record_result(request_id, error={"type": type(exc).__name__})
            request_audit.remember_model_metadata(key, metadata)
        self._window = context_budget.resolve_window(self.window_config, metadata)
        return self._window

    def _budget_messages(self, messages, *, tools=None, response_config=None, sdk=None):
        window = self._context_window(sdk)
        # Only the round being sent now may claim a compaction.
        self._last_compaction = {}
        status = context_budget.evaluate_budget(
            messages, tools=tools, response_config=response_config, window=window)
        self._last_budget_metadata = {
            "estimated_input_tokens": status.estimated_input_tokens,
            "reserved_output_tokens": status.reserved_output_tokens,
            "window_tokens": window.window_tokens, "window_source": window.source,
            "capacity_known": window.known, "estimator": "serialized-byte-upper-bound",
            "before_total_tokens": status.total_tokens, "level": status.level,
        }
        if status.level in {"compact", "unfit"}:
            try:
                reduced = context_budget.compact_completed_tool_turns(
                    messages, tools=tools, response_config=response_config, window=window)
            except context_budget.ContextBudgetError:
                request_audit.record_event("blocked", {
                    "stage": current_stage(), "model": self.model, "sent": False,
                    **self._last_budget_metadata})
                raise
            messages = reduced.messages
            status = reduced.after
            self._last_budget_metadata.update(
                estimated_input_tokens=status.estimated_input_tokens,
                after_total_tokens=status.total_tokens, removed_batches=reduced.removed_batches,
                level=status.level)
            request_audit.record_event("compaction", {
                "stage": current_stage(), "model": self.model, **self._last_budget_metadata})
            before_total = self._last_budget_metadata.get("before_total_tokens")
            stage = current_stage()
            self._last_compaction = {
                "removed_batches": reduced.removed_batches,
                "before_total_tokens": before_total,
                "after_total_tokens": status.total_tokens,
                "window_tokens": window.window_tokens,
                "level": status.level,
                "stage": stage,
            }
            # Back under the threshold: a later climb to 80% is a new warning.
            self._context_warned = False
            batches = reduced.removed_batches
            _emit_notice(
                "context.compaction",
                f"context compacted: removed {batches} completed tool "
                f"batch{'' if batches == 1 else 'es'}, est. "
                f"{_tokens_label(before_total)} -> {_tokens_label(status.total_tokens)} tokens "
                f"(level {status.level}, stage {stage or '?'})",
                **self._last_compaction,
            )
        elif status.level == "warning":
            request_audit.record_event("context_warning", {
                "stage": current_stage(), "model": self.model, **self._last_budget_metadata})
            if not self._context_warned:
                self._context_warned = True
                stage = current_stage() or "?"
                _emit_notice(
                    "context.warning",
                    f"context {int(round(status.utilization * 100))}% full: est. "
                    f"{_tokens_label(status.total_tokens)} / "
                    f"{_tokens_label(window.window_tokens)} tokens "
                    f"(compaction starts at 90%, stage {stage})",
                    stage=stage, total_tokens=status.total_tokens,
                    window_tokens=window.window_tokens, level=status.level,
                )
        return messages, status

    def _chat_reasoning_kwargs(self) -> dict[str, Any]:
        """extra_body/reasoning args for a chat completion, or {} when off."""
        if not self.thinking:
            return {}
        extra_body = (
            dict(self.thinking_body)
            if self.thinking_body is not None
            else dict(DEFAULT_THINKING_BODY)
        )
        if self.reasoning_effort:
            extra_body.setdefault("reasoning_effort", self.reasoning_effort)
        return {"extra_body": extra_body} if extra_body else {}

    def complete(
        self,
        system: str,
        user: str,
        *,
        fallback: str,
        response_format: dict[str, Any] | None = None,
    ) -> LlmResult:
        if not self.available:
            return LlmResult(fallback, used_llm=False)

        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=0)

        try:
            if self.api_mode == "chat":
                return self._chat(client, system, user, response_format=response_format)
            if self.api_mode == "responses":
                return self._responses(client, system, user, response_format=response_format)
        except Exception:
            if self.api_mode != "auto":
                raise
            # auto: try Responses first, then fall back to chat completions.
        try:
            return self._responses(client, system, user, response_format=response_format)
        except (context_budget.ContextBudgetError, request_audit.RequestAuditError,
                processes.ValidationCancelled, ResponseTerminalError):
            raise
        except Exception as responses_error:
            if _is_retryable_request_error(responses_error):
                raise
            try:
                result = self._chat(client, system, user, response_format=response_format)
            except Exception as chat_error:
                raise RuntimeError(
                    f"LLM call failed in both responses and chat modes. "
                    f"responses: {responses_error}; chat: {chat_error}"
                ) from responses_error
            # Record why responses was not used, so a run that captured no
            # thinking can be explained after the fact.
            try:
                result.fallback_reason = (
                    f"responses unavailable: {type(responses_error).__name__}: {responses_error}"
                )
            except Exception:  # pragma: no cover - foreign result object
                pass
            return result

    def complete_with_tools(
        self,
        system: str,
        user: str,
        *,
        tools: list[dict[str, Any]],
        tool_runner: Callable[[str, dict[str, Any]], str],
        max_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        max_calls_per_round: int = DEFAULT_MAX_TOOL_CALLS_PER_ROUND,
        max_total_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_tool_retries: int = DEFAULT_MAX_TOOL_RETRIES,
        round_recovery_limit: int = LLM_ROUND_RECOVERY_LIMIT,
        fallback: str = "",
        response_format: dict[str, Any] | None = None,
        deliverable_hint: str = "",
        nudge_on_tool_intent: bool = True,
        is_deliverable: Callable[[str], bool] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> LlmResult:
        """Run a bounded tool-calling loop over the configured endpoint.

        The model may call ``tools`` for at most ``max_rounds`` rounds and
        ``max_total_calls`` calls overall (0 disables the total cap). Each round
        executes at most ``max_calls_per_round`` parallel calls; the rest are
        answered with a skip notice so the API still sees a response for every
        call id. The final answer is produced with the tools withdrawn, after an
        explicit reminder to deliver, and is returned in ``LlmResult.text`` with
        the transcript in ``LlmResult.tool_calls``.

        Rounds follow ``api_mode`` through :meth:`model_round`: the Responses API
        when available, chat completions otherwise. The transcript stays in
        chat format throughout, so compaction, masking and the audit are shared by
        both endpoints. An endpoint that rejects the tools payload fails
        explicitly (or degrades to chat under ``auto``) rather than silently
        answering without tools.
        """
        if not self.available:
            return LlmResult(fallback, used_llm=False)

        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=0)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        transcript: list[dict[str, Any]] = []
        total_in = total_out = total_total = 0
        total_cached = 0
        cached_reported = False
        tool_rounds = 0
        total_calls = 0
        retries = 0
        retry_limit = max(0, int(max_tool_retries))
        corrective_turn = False
        nudges = 0
        max_nudges = 1 if nudge_on_tool_intent else 0
        empty_retries = 0
        round_recoveries = 0
        recovery_limit = max(0, int(round_recovery_limit))
        max_tool_rounds = max(0, int(max_rounds))
        round_cap = max(1, int(max_calls_per_round))
        total_cap = max(0, int(max_total_calls))
        mode = "chat+tools" if max_tool_rounds > 0 else "chat"

        for iteration in range(max_tool_rounds + retry_limit + 3 + recovery_limit):
            budget_exhausted = bool(total_cap) and total_calls >= total_cap
            correction = corrective_turn
            corrective_turn = False
            allow_tools = correction or (tool_rounds < max_tool_rounds and not budget_exhausted)
            if not allow_tools and tool_rounds:
                # One explicit nudge before the forced final answer.
                messages.append({"role": "user", "content": tool_budget_reminder(deliverable_hint)})
            try:
                round_ = self.model_round(
                    client,
                    messages,
                    allow_tools=allow_tools,
                    tools=tools,
                    response_format=response_format if not allow_tools else None,
                )
            except (processes.ValidationCancelled, processes.ProcessTerminationError):
                raise
            except ResponseTerminalError as exc:
                if not _recoverable_round_failure(exc) or round_recoveries >= recovery_limit:
                    raise
                # The partial reply is discarded, never executed, and ``messages``
                # is untouched, so the first recovery re-asks the identical
                # request. Later attempts carry one nudge to make the turn
                # smaller, because repeating the same overrun would only burn
                # more output tokens.
                round_recoveries += 1
                self._last_round_recovery = round_recoveries
                note_round_recovery(exc, recovery=round_recoveries,
                                    limit=recovery_limit, model=self.model)
                if round_recoveries == 2:
                    # One nudge only: repeating it would stack identical user
                    # turns and spend the very budget it is trying to save.
                    messages.append({"role": "user", "content": LLM_ROUND_RECOVERY_NUDGE})
                continue
            except Exception as exc:
                if not allow_tools:
                    raise
                raise RuntimeError(
                    f"tool-enabled model request failed: {type(exc).__name__}: {exc}"
                ) from exc
            mode = self._last_round_mode + ("+tools" if allow_tools else "")

            messages = list(getattr(self, "_prepared_messages", messages))
            inp, out, total = round_.input_tokens, round_.output_tokens, round_.total_tokens
            total_in += inp
            total_out += out
            total_total += total
            if round_.cached_input_tokens is not None:
                cached_reported = True
                total_cached += round_.cached_input_tokens
            record_usage(current_stage(), inp, out, total, round_.cached_input_tokens)

            message = round_.message
            tool_calls = _normalized_tool_calls(message)
            text = round_.text
            if not allow_tools or not tool_calls:
                intent_only = bool(allow_tools and looks_like_tool_intent(text))
                missing_deliverable = bool(
                    allow_tools
                    and is_deliverable is not None
                    and not is_deliverable(text)
                )
                empty_answer = not text.strip()
                if empty_answer and empty_retries < 1:
                    # A 200 response with no content and no tool call is a
                    # transport-level failure, not a design decision (run
                    # 20261003-095209: the analysis loop died on the sixth such
                    # answer after five productive rounds). Re-ask once; the
                    # answer still may not be fabricated, so a second empty
                    # reply raises below.
                    empty_retries += 1
                    messages.append({"role": "user", "content": EMPTY_ANSWER_NUDGE})
                    continue
                if nudges < max_nudges and (intent_only or missing_deliverable):
                    # The model's reply cannot be used: either it announced a read
                    # without calling a tool, or a rung that requires a delivery
                    # block got none. Let it retry once with tools still available
                    # instead of wasting the remaining budget.
                    nudges += 1
                    messages.append(_assistant_text_message(message, text))
                    messages.append(
                        {
                            "role": "user",
                            "content": TOOL_INTENT_NUDGE if intent_only else DELIVERABLE_NUDGE,
                        }
                    )
                    continue
                # Either the model answered, or it kept asking for tools after
                # they were withdrawn. Do not turn an empty answer into a
                # fabricated success when no deliverable was submitted.
                if empty_answer:
                    raise RuntimeError("tool-enabled model returned an empty stage answer")
                return clean_llm_text(
                    LlmResult(
                        text,
                        used_llm=True,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        total_tokens=total_total,
                        cached_input_tokens=total_cached if cached_reported else None,
                        reasoning=round_.reasoning,
                        model=self.model,
                        api_mode_used=mode,
                        finish_reason=round_.finish_reason,
                        reasoning_source=round_.reasoning_source,
                        extra_keys=round_.extra_keys,
                        tool_calls=tuple(transcript),
                        tool_rounds=tool_rounds,
                        round_recoveries=round_recoveries,
                        fallback_reason=self._responses_fallback_reason,
                        context_compaction=dict(self._last_compaction),
                    )
                )

            tool_rounds += 1
            assistant = _assistant_tool_message(message, tool_calls)
            if assistant.get("tool_calls") or assistant.get("content"):
                messages.append(assistant)
            retry_exhausted = False
            tool_messages = []
            for index, call in enumerate(tool_calls):
                name = call["name"]
                arguments = _parse_tool_arguments(call["arguments"])
                over_round = index >= round_cap
                over_total = not correction and bool(total_cap) and total_calls >= total_cap
                if retry_exhausted:
                    observation, ok = "skipped: tool retry budget exhausted", False
                elif call.get("error"):
                    observation, ok = call["error"], False
                elif over_round or over_total:
                    observation = (
                        "skipped: tool-call budget reached; produce the final "
                        "deliverable instead of reading more"
                    )
                    ok = False
                else:
                    try:
                        observation = tool_runner(name, arguments)
                        # Keep the string runner API, but do not count error text
                        # or a rendered "check failed" as a successful observation.
                        ok = tools_mod.tool_result_ok(observation)
                    except (processes.ValidationCancelled, processes.ProcessTerminationError):
                        raise
                    except Exception as exc:
                        observation = f"tool error: {type(exc).__name__}: {exc}"
                        ok = False
                    total_calls += 1
                if not ok and not observation.startswith("skipped:"):
                    observation, retries, retry_exhausted = tool_failure_feedback(observation, retries, retry_limit)
                    corrective_turn = not retry_exhausted
                entry = {
                    "round": tool_rounds,
                    "name": name,
                    "arguments": arguments,
                    "result": observation,
                    "ok": ok,
                }
                transcript.append(entry)
                if on_tool_call is not None:
                    on_tool_call(entry)
                tool_messages.append({"role": "user", "content": observation} if call.get("error") else
                                     {"role": "tool", "tool_call_id": call["id"], "content": observation})
            messages.extend(sorted(tool_messages, key=lambda message: message["role"] != "tool"))
            if retry_exhausted:
                raise failures.StageDeliveryFailure(
                    "tool retry budget exhausted", tool_calls=tuple(transcript),
                    terminal_reason="tool_retries_exhausted")

        raise RuntimeError("tool-enabled model exhausted its rounds without a stage answer")

    def _responses_stream(self, stream) -> LlmResult:
        """Consume a Responses event stream into a result.

        Accumulates output text, the reasoning summary, and the final usage.
        """
        stage = current_stage()
        started = time.monotonic()
        _emit_stream(stage, "start", 0)
        text_parts: list[str] = []
        reason_parts: list[str] = []
        usage = None
        response = None
        last_emit = started
        stream_error = ""
        completed = False
        output_observed = False
        for event in stream:
            etype = str(getattr(event, "type", "") or "")
            output_observed |= etype.startswith(("response.output_", "response.function_call_", "response.reasoning_"))
            if etype in ("error", "response.failed"):
                stream_error = _responses_stream_error(event)
            if etype == "response.output_text.delta":
                piece = getattr(event, "delta", "") or ""
                if piece:
                    text_parts.append(str(piece))
            elif etype in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                piece = getattr(event, "delta", "") or ""
                if piece:
                    reason_parts.append(str(piece))
            elif etype in ("response.completed", "response.done", "response.incomplete"):
                completed = True
                response = getattr(event, "response", None)
                _reject_incomplete(response, event_incomplete=etype == "response.incomplete")
                usage = getattr(response, "usage", None) if response is not None else None
            now = time.monotonic()
            if now - last_emit >= _STREAM_EMIT_INTERVAL:
                last_emit = now
                _emit_stream(
                    stage,
                    "content",
                    len("".join(text_parts)),
                    thinking_chars=len("".join(reason_parts)),
                )
        if stream_error:
            raise RuntimeError(f"responses stream error: {stream_error}")
        if not completed:
            if not output_observed:
                # Preserve the empty-stream compatibility fallback.
                raise RuntimeError("responses stream produced no content")
            raise ResponseStreamEOFError("responses stream ended without a terminal event")
        text, inline = split_reasoning("".join(text_parts))
        # Streamed deltas are fragments of one string: concatenate, do not join.
        summary = "".join(reason_parts).strip()
        api_source = "responses.reasoning_summary.delta" if summary else ""
        inp, out, total = _usage_counts(usage, "responses")
        cached = _cached_usage(usage, "responses")
        record_usage(stage, inp, out, total, cached)
        result = LlmResult(
            text,
            used_llm=True,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=total,
            cached_input_tokens=cached,
            reasoning=_merge_reasoning(summary, inline),
            model=self.model,
            api_mode_used="responses",
            finish_reason=str(getattr(response, "status", "") or ""),
            reasoning_source=_reasoning_source(api_source, inline),
            extra_keys=("stream",),
        )
        return clean_llm_text(result)

    def _responses(
        self,
        client,
        system: str,
        user: str,
        *,
        response_format: dict[str, Any] | None = None,
    ) -> LlmResult:
        kwargs: dict = {"max_output_tokens": self._context_window(client).output_reserve_tokens}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.timeout:
            kwargs["timeout"] = self.timeout
        if response_format is not None:
            kwargs["text"] = {"format": response_format}
        if self.thinking:
            reasoning: dict[str, Any] = {}
            if self.reasoning_effort:
                reasoning["effort"] = self.reasoning_effort
            if self.reasoning_summary:
                # Without this the reasoning items come back with an empty
                # summary and no thinking can be captured.
                reasoning["summary"] = self.reasoning_summary
            kwargs["reasoning"] = reasoning or {"effort": DEFAULT_REASONING_EFFORT}
        fallback_reason = ""
        if self.stream:
            inputs, budget = self._budget_messages(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_config={k: v for k, v in kwargs.items() if k != "timeout"}, sdk=client)
            # Count retries over the entire Responses stream, not just the initial
            # SDK call: compatible gateways may report an upstream 429 mid-SSE.
            for retry_index in range(LLM_REQUEST_MAX_RETRIES + 1):
                try:
                    stream, request_id = self._sdk_request(
                        client, "responses",
                        {"model": self.model, "input": inputs, "stream": True, **kwargs},
                        budget=budget, max_retries=0)
                except (context_budget.ContextBudgetError, request_audit.RequestAuditError,
                        processes.ValidationCancelled, ResponseTerminalError):
                    raise
                except Exception as exc:
                    if _is_retryable_request_error(exc):
                        if retry_index >= LLM_REQUEST_MAX_RETRIES:
                            raise
                        _wait_request_retry(_request_retry_delay(retry_index, exc), exc, retry_index)
                        continue
                    if retry_index >= LLM_REQUEST_MAX_RETRIES:
                        raise
                    fallback_reason = f"streaming unavailable: {type(exc).__name__}: {exc}"
                    response = self._responses_create(
                        client, system, user, kwargs,
                        max_retries=LLM_REQUEST_MAX_RETRIES - retry_index - 1)
                    return self._responses_result(response, fallback_reason)
                if hasattr(stream, "output") or hasattr(stream, "output_text"):
                    # Some gateways ignore stream=True and return the response.
                    fallback_reason = "streaming ignored by the endpoint"
                    return self._responses_result(stream, fallback_reason)
                try:
                    try:
                        result = self._responses_stream(stream)
                    finally:
                        _close_stream(stream)
                except Exception as exc:
                    retry = (retry_index < LLM_REQUEST_MAX_RETRIES
                             and _is_retryable_request_error(exc))
                    error = _request_error_details(exc, self.api_key)
                    if retry:
                        delay = _request_retry_delay(retry_index, exc)
                        error.update(retry_number=retry_index + 1, retry_delay_seconds=delay)
                    request_audit.record_result(request_id, error=error)
                    if not retry:
                        raise
                    _wait_request_retry(delay, exc, retry_index)
                    continue
                request_audit.record_result(
                    request_id,
                    result={"status": "completed", "input_tokens": result.input_tokens,
                            "cached_input_tokens": result.cached_input_tokens},
                )
                return result
        return self._responses_result(
            self._responses_create(client, system, user, kwargs), fallback_reason
        )

    def _responses_create(
        self, client, system: str, user: str, kwargs: dict, *, max_retries: int | None = None,
    ):
        """Non-streaming Responses; summary fallback shares the retry budget."""
        inputs = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        inputs, budget = self._budget_messages(
            inputs, response_config={k: v for k, v in kwargs.items() if k != "timeout"}, sdk=client)
        retry_limit = (LLM_REQUEST_MAX_RETRIES if max_retries is None
                       else min(LLM_REQUEST_MAX_RETRIES, max(0, int(max_retries))))
        for retry_index in range(retry_limit + 1):
            try:
                response, _ = self._sdk_request(
                    client, "responses", {"model": self.model, "input": inputs, **kwargs},
                    budget=budget, max_retries=0)
                return response
            except (context_budget.ContextBudgetError, request_audit.RequestAuditError,
                    processes.ValidationCancelled):
                raise
            except Exception as exc:
                if retry_index >= retry_limit:
                    raise
                if _is_retryable_request_error(exc):
                    _wait_request_retry(_request_retry_delay(retry_index, exc), exc, retry_index)
                    continue
                reasoning = kwargs.get("reasoning")
                text = str(exc)
                if (not isinstance(reasoning, dict) or "summary" not in reasoning
                        or "summary" not in text.lower() or not _STREAM_REFUSAL.search(text)):
                    raise
                kwargs["reasoning"] = {k: v for k, v in reasoning.items() if k != "summary"}
        raise AssertionError("unreachable: bounded Responses request retries exhausted")

    def _responses_result(self, response, fallback_reason: str = "") -> LlmResult:
        _reject_incomplete(response)
        inp, out, total = _extract_usage(response, "responses")
        cached = _cached_usage(getattr(response, "usage", None), "responses")
        record_usage(current_stage(), inp, out, total, cached)
        text, inline = split_reasoning(getattr(response, "output_text", "") or "")
        api_reasoning, api_source = _extract_responses_reasoning(response)
        result = LlmResult(
            text,
            used_llm=True,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=total,
            cached_input_tokens=cached,
            reasoning=_merge_reasoning(api_reasoning, inline),
            model=self.model,
            api_mode_used="responses",
            finish_reason=str(getattr(response, "status", "") or ""),
            reasoning_source=_reasoning_source(api_source, inline),
            extra_keys=_responses_item_types(response),
            fallback_reason=fallback_reason,
            context_compaction=dict(self._last_compaction),
        )
        return clean_llm_text(result)

    @staticmethod
    def _audit_usage(response, endpoint: str) -> dict[str, int | None]:
        usage = getattr(response, "usage", None)
        inp, out, total = _extract_usage(response, "chat" if endpoint == "chat" else "responses")
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total,
                "cached_input_tokens": _cached_usage(usage, "chat" if endpoint == "chat" else "responses")}

    def _sdk_request(
        self, sdk, endpoint: str, body: dict[str, Any], *, budget=None,
        max_retries: int | None = None,
    ):
        from urllib.parse import urlsplit
        body = source_visibility.mask_model_payload(body)
        metadata = {"stage": current_stage(), "endpoint": endpoint,
                    "base_url_host": urlsplit(self.base_url or "").hostname or "", "model": self.model}
        if budget is not None:
            metadata["context_budget"] = dict(self._last_budget_metadata)
        # SDK-only options do not belong to HTTP JSON. extra_body is merged by
        # the SDK, so audit the actual application body rather than its wrapper.
        payload = {key: value for key, value in body.items() if key not in {"timeout", "extra_body"}}
        payload.update(body.get("extra_body") or {})
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        import hashlib
        metadata["request_body_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
        prior_payload = request_audit.previous_payload(
            (self.base_url or "", self.model, endpoint), serialized) or self._previous_payload
        if prior_payload is not None:
            common = 0
            for left, right in zip(serialized, prior_payload):
                if left != right:
                    break
                common += 1
            metadata["common_prefix_chars"] = common  # diagnostic, NOT provider cached tokens
        self._previous_payload = serialized
        target = sdk.chat.completions.create if endpoint == "chat" else sdk.responses.create
        retry_limit = (LLM_REQUEST_MAX_RETRIES if max_retries is None
                       else min(LLM_REQUEST_MAX_RETRIES, max(0, int(max_retries))))

        for retry_index in range(retry_limit + 1):
            self._request_attempt += 1
            attempt_metadata = {
                **metadata,
                "attempt": self._request_attempt,
                "parent_request_id": self._last_request_id,
            }
            processes.check_cancelled()
            request_id = request_audit.record_request(payload, metadata=attempt_metadata)
            self._last_request_id = request_id
            try:
                response = target(**body)
                # Streaming responses are consumed by their caller. Persist the
                # initiating request immediately; record completion after consumption.
                if body.get("stream") and not hasattr(response, "choices") and not hasattr(response, "output"):
                    return response, request_id
                if endpoint == "responses":
                    _reject_incomplete(response)
                usage = self._audit_usage(response, endpoint)
                request_audit.record_result(request_id, result={"status": "received",
                    "response_id": str(getattr(response, "id", "") or ""),
                    "usage": usage,
                    "input_estimate_error": (usage["input_tokens"] - budget.estimated_input_tokens)
                    if budget is not None and usage["input_tokens"] else None})
                return response, request_id
            except Exception as exc:
                retry = retry_index < retry_limit and _is_retryable_request_error(exc)
                error = _request_error_details(exc, self.api_key)
                if retry:
                    delay = _request_retry_delay(retry_index, exc)
                    error.update(retry_number=retry_index + 1, retry_delay_seconds=delay)
                request_audit.record_result(request_id, error=error)
                if not retry:
                    raise
                _wait_request_retry(delay, exc, retry_index)

    def _chat_round(
        self,
        client,
        messages: list[dict[str, Any]],
        *,
        allow_tools: bool,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | None = None,
    ) -> "_ChatRound":
        """One chat completion, streamed when enabled (falls back if refused)."""
        kwargs: dict[str, Any] = {
            "max_completion_tokens": self._context_window(client).output_reserve_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.timeout:
            kwargs["timeout"] = self.timeout
        kwargs.update(self._chat_reasoning_kwargs())
        if allow_tools and tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif response_format is not None:
            kwargs["response_format"] = response_format
        messages, budget = self._budget_messages(
            source_visibility.mask_model_payload(messages), tools=kwargs.get("tools"), response_config={k: v for k, v in kwargs.items()
            if k not in {"tools", "timeout"}}, sdk=client)
        self._prepared_messages = messages
        if not self.stream:
            response, _ = self._sdk_request(
                client, "chat", {"model": self.model, "messages": messages, **kwargs}, budget=budget)
            return _chat_round_from_response(response)
        stream_kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
        # Count retries across both request creation and stream consumption. The
        # SDK call can return HTTP 200 before a gateway emits its upstream 429 in
        # a later SSE chunk, so retrying only target(**body) is insufficient.
        for retry_index in range(LLM_REQUEST_MAX_RETRIES + 1):
            try:
                stream, request_id = self._sdk_request(
                    client, "chat", {"model": self.model, "messages": messages, **stream_kwargs},
                    budget=budget, max_retries=0)
            except context_budget.ContextBudgetError:
                raise
            except Exception as exc:
                if _is_retryable_request_error(exc):
                    if retry_index >= LLM_REQUEST_MAX_RETRIES:
                        raise
                    _wait_request_retry(_request_retry_delay(retry_index, exc), exc, retry_index)
                    continue
                if not _streaming_unsupported(exc):
                    # Not a streaming compatibility problem (for example the
                    # tools payload was rejected); preserve the original error.
                    raise
                # Compatibility fallback shares the original request budget.
                if retry_index >= LLM_REQUEST_MAX_RETRIES:
                    raise
                response, _ = self._sdk_request(
                    client, "chat", {"model": self.model, "messages": messages, **kwargs},
                    budget=budget, max_retries=LLM_REQUEST_MAX_RETRIES - retry_index - 1)
                round_ = _chat_round_from_response(response)
                round_.fallback_reason = f"streaming unavailable: {type(exc).__name__}: {exc}"
                return round_

            if hasattr(stream, "choices"):
                # Some gateways ignore stream=True and return the whole completion.
                round_ = _chat_round_from_response(stream)
                round_.fallback_reason = "streaming ignored by the endpoint"
                return round_
            try:
                try:
                    round_ = _chat_round_from_stream(stream)
                finally:
                    _close_stream(stream)
            except Exception as exc:
                retry = (retry_index < LLM_REQUEST_MAX_RETRIES
                         and _is_retryable_request_error(exc))
                error = _request_error_details(exc, self.api_key)
                if retry:
                    delay = _request_retry_delay(retry_index, exc)
                    error.update(retry_number=retry_index + 1, retry_delay_seconds=delay)
                request_audit.record_result(request_id, error=error)
                if not retry:
                    raise
                _wait_request_retry(delay, exc, retry_index)
                continue
            request_audit.record_result(
                request_id,
                result={"status": "completed", "input_tokens": round_.input_tokens,
                        "output_tokens": round_.output_tokens,
                        "cached_input_tokens": round_.cached_input_tokens},
                metadata={"reasoning_chars": len(round_.reasoning),
                          "reasoning_source": round_.reasoning_source,
                          "reasoning_tokens": round_.reasoning_tokens,
                          "response_extra_keys": list(round_.extra_keys)},
            )
            return round_
        raise AssertionError("unreachable: bounded chat stream retry loop exhausted")

    def _responses_round(
        self,
        client,
        messages: list[dict[str, Any]],
        *,
        allow_tools: bool,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | None = None,
    ) -> "_ChatRound":
        """One Responses round returned in the same shape as ``_chat_round``.

        Keeps every framework invariant on the chat-format transcript: source
        masking and context compaction still run on ``messages`` before the
        one-way translation to Responses items.
        """
        kwargs: dict[str, Any] = {
            "max_output_tokens": self._context_window(client).output_reserve_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.timeout:
            kwargs["timeout"] = self.timeout
        if allow_tools and tools:
            # /responses uses the flat tool shape, not the chat ``function`` nesting.
            kwargs["tools"] = _responses_tools(tools)
            kwargs["tool_choice"] = "auto"
        elif response_format is not None:
            kwargs["text"] = {"format": response_format}
        if self.thinking:
            reasoning: dict[str, Any] = {}
            if self.reasoning_effort:
                reasoning["effort"] = self.reasoning_effort
            if self.reasoning_summary:
                reasoning["summary"] = self.reasoning_summary
            kwargs["reasoning"] = reasoning or {"effort": DEFAULT_REASONING_EFFORT}
        messages, budget = self._budget_messages(
            source_visibility.mask_model_payload(messages),
            tools=kwargs.get("tools"),
            response_config={k: v for k, v in kwargs.items() if k not in {"tools", "timeout"}},
            sdk=client,
        )
        self._prepared_messages = messages
        body = {"model": self.model, "input": _responses_items(messages), **kwargs}
        if not self.stream:
            response, _ = self._sdk_request(client, "responses", body, budget=budget)
            return _responses_round_from_response(response)
        stream_body = {**body, "stream": True}
        for retry_index in range(LLM_REQUEST_MAX_RETRIES + 1):
            try:
                stream, request_id = self._sdk_request(
                    client, "responses", stream_body, budget=budget, max_retries=0)
            except (context_budget.ContextBudgetError, request_audit.RequestAuditError,
                    processes.ValidationCancelled, ResponseTerminalError):
                raise
            except Exception as exc:
                if _is_retryable_request_error(exc):
                    if retry_index >= LLM_REQUEST_MAX_RETRIES:
                        raise
                    _wait_request_retry(_request_retry_delay(retry_index, exc), exc, retry_index)
                    continue
                if not _streaming_unsupported(exc):
                    # Not a streaming-compatibility problem (for example the
                    # tools payload was rejected); preserve the original error
                    # so api_mode=auto can decide whether to fall back.
                    raise
                if retry_index >= LLM_REQUEST_MAX_RETRIES:
                    raise
                response, _ = self._sdk_request(
                    client, "responses", body, budget=budget,
                    max_retries=LLM_REQUEST_MAX_RETRIES - retry_index - 1)
                round_ = _responses_round_from_response(response)
                round_.fallback_reason = f"streaming unavailable: {type(exc).__name__}: {exc}"
                return round_
            if hasattr(stream, "output") or hasattr(stream, "output_text"):
                # Some gateways ignore stream=True and return the whole response.
                round_ = _responses_round_from_response(stream)
                round_.fallback_reason = "streaming ignored by the endpoint"
                return round_
            try:
                try:
                    round_ = _responses_round_from_stream(stream)
                finally:
                    _close_stream(stream)
            except Exception as exc:
                if "produced no content" in str(exc):
                    # Some gateways drop a typed SSE error. Audit the failed
                    # stream before a diagnostic non-streaming request; both
                    # attempts consume the same bounded request budget.
                    request_audit.record_result(
                        request_id, error=_request_error_details(exc, self.api_key))
                    if retry_index >= LLM_REQUEST_MAX_RETRIES:
                        raise
                    response, _ = self._sdk_request(
                        client, "responses", body, budget=budget,
                        max_retries=LLM_REQUEST_MAX_RETRIES - retry_index - 1)
                    return _responses_round_from_response(response)
                retry = (retry_index < LLM_REQUEST_MAX_RETRIES
                         and _is_retryable_request_error(exc))
                error = _request_error_details(exc, self.api_key)
                if retry:
                    delay = _request_retry_delay(retry_index, exc)
                    error.update(retry_number=retry_index + 1, retry_delay_seconds=delay)
                request_audit.record_result(request_id, error=error)
                if not retry:
                    raise
                _wait_request_retry(delay, exc, retry_index)
                continue
            request_audit.record_result(
                request_id,
                result={"status": "completed", "input_tokens": round_.input_tokens,
                        "output_tokens": round_.output_tokens,
                        "cached_input_tokens": round_.cached_input_tokens},
                metadata={"reasoning_chars": len(round_.reasoning),
                          "reasoning_source": round_.reasoning_source,
                          "reasoning_tokens": round_.reasoning_tokens,
                          "response_extra_keys": list(round_.extra_keys)},
            )
            return round_
        raise AssertionError("unreachable: bounded responses stream retry loop exhausted")

    def model_round(
        self,
        client,
        messages: list[dict[str, Any]],
        *,
        allow_tools: bool,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | None = None,
    ) -> "_ChatRound":
        """One model round on the configured endpoint, for any tool loop.

        ``api_mode`` means what it means for :meth:`complete`: ``responses``
        pins the Responses API, ``chat`` pins chat completions, and ``auto``
        prefers Responses, falling back to chat completions once when the
        endpoint or model rejects the Responses request. The fallback is
        remembered on the client, so later rounds go straight to chat instead
        of spending a rejected request each turn.
        """
        if self.api_mode == "chat" or self._responses_unsupported or (
                (self.base_url or "", self.model) in _RESPONSES_ROUTE_MISSING):
            round_ = self._chat_round(
                client, messages, allow_tools=allow_tools, tools=tools,
                response_format=response_format,
            )
            self._last_round_mode = "chat"
            return round_
        try:
            round_ = self._responses_round(
                client, messages, allow_tools=allow_tools, tools=tools,
                response_format=response_format,
            )
            self._last_round_mode = "responses"
            return round_
        except (context_budget.ContextBudgetError, request_audit.RequestAuditError,
                processes.ValidationCancelled, ResponseTerminalError):
            raise
        except Exception as exc:
            if self.api_mode != "auto" or _is_retryable_request_error(exc):
                raise
            self._responses_unsupported = True
            self._responses_fallback_reason = (
                f"responses unavailable: {type(exc).__name__}: {exc}"
            )
            if _responses_route_missing(exc):
                # Not a per-call accident: this model group has no route.
                _RESPONSES_ROUTE_MISSING.add((self.base_url or "", self.model))
            round_ = self._chat_round(
                client, messages, allow_tools=allow_tools, tools=tools,
                response_format=response_format,
            )
            self._last_round_mode = "chat"
            return round_

    def _chat(
        self,
        client,
        system: str,
        user: str,
        *,
        response_format: dict[str, Any] | None = None,
    ) -> LlmResult:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        round_ = self._chat_round(
            client, messages, allow_tools=False, tools=None, response_format=response_format
        )
        record_usage(current_stage(), round_.input_tokens, round_.output_tokens,
                     round_.total_tokens, round_.cached_input_tokens)
        result = LlmResult(
            round_.text,
            used_llm=True,
            input_tokens=round_.input_tokens,
            output_tokens=round_.output_tokens,
            total_tokens=round_.total_tokens,
            cached_input_tokens=round_.cached_input_tokens,
            reasoning=round_.reasoning,
            model=self.model,
            api_mode_used="chat",
            finish_reason=round_.finish_reason,
            reasoning_source=round_.reasoning_source,
            extra_keys=round_.extra_keys,
            fallback_reason=round_.fallback_reason,
            context_compaction=dict(self._last_compaction),
        )
        return clean_llm_text(result)
