"""Per-turn/step stats, LLM fetch inspection, and Animas runtime tree inspection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from animas import Context

from magimoire.session.projections import first_token_time
from magimoire.session.store import Session

_SECRET_KEY_FRAGMENTS = ("secret", "token", "key", "password", "auth", "credential")


def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in _SECRET_KEY_FRAGMENTS)


def redact_mapping(value: Any) -> Any:
    """Recursively redact sensitive fields in config/header mappings."""
    if isinstance(value, Mapping):
        return {
            str(k): ("***" if _is_secret_key(str(k)) else redact_mapping(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_mapping(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _as_cost(usage: Mapping[str, Any]) -> float:
    raw = usage.get("cost")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, float(raw))
    if isinstance(raw, Mapping):
        total = raw.get("total")
        if isinstance(total, (int, float)) and not isinstance(total, bool):
            return max(0.0, float(total))
    return 0.0


def _cache_hit_percent(
    uncached_input: int, cache_read: int, cache_write: int
) -> float | None:
    denom = uncached_input + cache_read + cache_write
    if denom <= 0:
        return None
    return round((cache_read / denom) * 100.0, 1)


def derive_session_stats_detail(
    session: Session,
    *,
    projections: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive per-turn, per-step, and aggregate observability stats from *session*."""
    current_provider = ""
    current_model = ""
    current_context_window = 0
    open_steps: dict[tuple[int, int], dict[str, Any]] = {}
    pending_calls: dict[str, tuple[float, int, int]] = {}
    steps_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    step_order: list[tuple[int, int]] = []
    compactions_by_turn: dict[int, int] = {}

    def _ensure_step(turn: int, step: int, seq: int) -> dict[str, Any]:
        key = (turn, step)
        entry = steps_by_key.get(key)
        if entry is None:
            entry = {
                "turn": turn,
                "step": step,
                "seq": seq,
                "provider": current_provider,
                "model": current_model,
                "contextTokens": 0,
                "contextWindow": current_context_window,
                "ttftMs": 0.0,
                "llmMs": 0.0,
                "toolMs": 0.0,
                "decodeMs": 0.0,
                "tps": 0.0,
                "uncachedInputTokens": 0,
                "cacheReadTokens": 0,
                "cacheWriteTokens": 0,
                "outputTokens": 0,
                "totalTokens": 0,
                "cacheHitPercent": None,
                "costUsd": 0.0,
                "toolCallCount": 0,
            }
            steps_by_key[key] = entry
            step_order.append(key)
        return entry

    last_step_key: tuple[int, int] | None = None
    for event in session.events:
        payload = event.payload
        event_ms = event.timestamp * 1000.0
        etype = event.type

        if etype == "request/context":
            current_provider = str(payload.get("provider") or current_provider)
            current_model = str(payload.get("model") or current_model)
            cw = _as_int(payload.get("contextWindow"))
            if cw > 0:
                current_context_window = cw
        elif etype == "step/start":
            ts = _turn_step(payload)
            if ts is not None:
                last_step_key = ts
                entry = _ensure_step(ts[0], ts[1], event.seq)
                entry["provider"] = current_provider
                entry["model"] = current_model
                entry["contextWindow"] = current_context_window
                open_steps[ts] = {
                    "start_ms": event_ms,
                    "first_token_ms": None,
                }
        elif etype == "assistant/attempt":
            ts = _turn_step(payload)
            open_info = open_steps.get(ts) if ts is not None else None
            if open_info is not None and open_info["first_token_ms"] is None:
                open_info["first_token_ms"] = first_token_time(payload.get("stream"))
        elif etype == "assistant/message":
            ts = _turn_step(payload)
            if ts is not None:
                entry = _ensure_step(ts[0], ts[1], event.seq)
                open_info = open_steps.pop(ts, None)
                if open_info is not None:
                    start_ms = float(open_info["start_ms"])
                    entry["llmMs"] += max(0.0, event_ms - start_ms)
                    ft = open_info["first_token_ms"]
                    if ft is None:
                        ft = first_token_time(payload.get("stream"))
                    if ft is not None:
                        entry["ttftMs"] = max(0.0, float(ft) - start_ms)
                        entry["decodeMs"] += max(0.0, event_ms - float(ft))
                usage = payload.get("usage")
                if isinstance(usage, Mapping):
                    uncached = _as_int(usage.get("inputTokens"))
                    cache_read = _as_int(usage.get("cacheReadTokens"))
                    cache_write = _as_int(usage.get("cacheWriteTokens"))
                    output_toks = _as_int(usage.get("outputTokens"))
                    total_toks = _as_int(usage.get("totalTokens")) or (
                        uncached + cache_read + cache_write + output_toks
                    )
                    entry["uncachedInputTokens"] += uncached
                    entry["cacheReadTokens"] += cache_read
                    entry["cacheWriteTokens"] += cache_write
                    entry["outputTokens"] += output_toks
                    entry["totalTokens"] += total_toks
                    entry["contextTokens"] = uncached + cache_read + cache_write
                    entry["cacheHitPercent"] = _cache_hit_percent(
                        entry["uncachedInputTokens"],
                        entry["cacheReadTokens"],
                        entry["cacheWriteTokens"],
                    )
                    entry["costUsd"] += _as_cost(usage)
                    if entry["decodeMs"] > 0 and entry["outputTokens"] > 0:
                        entry["tps"] = round(
                            entry["outputTokens"] / (entry["decodeMs"] / 1000.0), 2
                        )
        elif etype == "tool/call":
            call_id = payload.get("callId")
            if isinstance(call_id, str) and last_step_key is not None:
                t_num, s_num = last_step_key
                entry = _ensure_step(t_num, s_num, event.seq)
                entry["toolCallCount"] += 1
                pending_calls[call_id] = (event_ms, t_num, s_num)
        elif etype == "tool/result":
            message = payload.get("message")
            source = message.get("source") if isinstance(message, Mapping) else None
            call_id = source.get("callId") if isinstance(source, Mapping) else None
            if isinstance(call_id, str) and call_id in pending_calls:
                start_ms, t_num, s_num = pending_calls.pop(call_id)
                entry = _ensure_step(t_num, s_num, event.seq)
                entry["toolMs"] += max(0.0, event_ms - start_ms)
        elif etype == "compaction/summary":
            turn = payload.get("turn")
            if isinstance(turn, int) and not isinstance(turn, bool):
                compactions_by_turn[turn] = compactions_by_turn.get(turn, 0) + 1
        elif etype == "turn/end":
            pending_calls.clear()

    steps = [steps_by_key[k] for k in step_order]
    turns_map: dict[int, dict[str, Any]] = {}
    turn_order: list[int] = []
    for step_row in steps:
        t_num = int(step_row["turn"])
        t_row = turns_map.get(t_num)
        if t_row is None:
            t_row = {
                "turn": t_num,
                "provider": step_row["provider"],
                "model": step_row["model"],
                "steps": 0,
                "contextTokens": 0,
                "contextWindow": step_row["contextWindow"],
                "ttftMs": 0.0,
                "llmMs": 0.0,
                "toolMs": 0.0,
                "decodeMs": 0.0,
                "tps": 0.0,
                "uncachedInputTokens": 0,
                "cacheReadTokens": 0,
                "cacheWriteTokens": 0,
                "outputTokens": 0,
                "totalTokens": 0,
                "cacheHitPercent": None,
                "costUsd": 0.0,
                "toolCalls": 0,
                "compactions": compactions_by_turn.get(t_num, 0),
                "_ttft_count": 0,
            }
            turns_map[t_num] = t_row
            turn_order.append(t_num)
        t_row["steps"] += 1
        t_row["provider"] = step_row["provider"] or t_row["provider"]
        t_row["model"] = step_row["model"] or t_row["model"]
        t_row["contextWindow"] = step_row["contextWindow"] or t_row["contextWindow"]
        if step_row["contextTokens"] > 0:
            t_row["contextTokens"] = step_row["contextTokens"]
        if step_row["ttftMs"] > 0:
            t_row["ttftMs"] += step_row["ttftMs"]
            t_row["_ttft_count"] += 1
        t_row["llmMs"] += step_row["llmMs"]
        t_row["toolMs"] += step_row["toolMs"]
        t_row["decodeMs"] += step_row["decodeMs"]
        t_row["uncachedInputTokens"] += step_row["uncachedInputTokens"]
        t_row["cacheReadTokens"] += step_row["cacheReadTokens"]
        t_row["cacheWriteTokens"] += step_row["cacheWriteTokens"]
        t_row["outputTokens"] += step_row["outputTokens"]
        t_row["totalTokens"] += step_row["totalTokens"]
        t_row["costUsd"] += step_row["costUsd"]
        t_row["toolCalls"] += step_row["toolCallCount"]

    turns: list[dict[str, Any]] = []
    for t_num in turn_order:
        t_row = turns_map[t_num]
        ttft_count = t_row.pop("_ttft_count")
        if ttft_count > 0:
            t_row["ttftMs"] = round(t_row["ttftMs"] / ttft_count, 2)
        if t_row["decodeMs"] > 0 and t_row["outputTokens"] > 0:
            t_row["tps"] = round(
                t_row["outputTokens"] / (t_row["decodeMs"] / 1000.0), 2
            )
        t_row["cacheHitPercent"] = _cache_hit_percent(
            t_row["uncachedInputTokens"],
            t_row["cacheReadTokens"],
            t_row["cacheWriteTokens"],
        )
        turns.append(t_row)

    proj_values = dict(projections or {})
    stats_proj = dict(proj_values.get("sessionStats") or {})
    usage_proj = dict(proj_values.get("tokenUsage") or {})
    pressure_proj = dict(proj_values.get("contextPressure") or {})

    uncached_total = int(
        usage_proj.get(
            "uncachedInputTokens",
            sum(s["uncachedInputTokens"] for s in steps),
        )
    )
    cache_read_total = int(
        usage_proj.get(
            "cacheReadTokens",
            sum(s["cacheReadTokens"] for s in steps),
        )
    )
    cache_write_total = int(
        usage_proj.get(
            "cacheWriteTokens",
            sum(s["cacheWriteTokens"] for s in steps),
        )
    )
    output_total = int(
        usage_proj.get(
            "outputTokens",
            sum(s["outputTokens"] for s in steps),
        )
    )
    total_tokens = uncached_total + cache_read_total + cache_write_total + output_total
    decode_ms = float(stats_proj.get("decode_ms", sum(s["decodeMs"] for s in steps)))
    decode_tokens = int(
        stats_proj.get("decode_tokens", sum(s["outputTokens"] for s in steps))
    )

    summary = {
        "turns": int(stats_proj.get("turns", len(turns))),
        "steps": int(stats_proj.get("steps", len(steps))),
        "llmMs": float(stats_proj.get("llm_ms", sum(s["llmMs"] for s in steps))),
        "toolMs": float(stats_proj.get("tool_ms", sum(s["toolMs"] for s in steps))),
        "ttftMs": float(stats_proj.get("ttft_ms", sum(s["ttftMs"] for s in steps))),
        "ttftSteps": int(
            stats_proj.get("ttft_steps", sum(1 for s in steps if s["ttftMs"] > 0))
        ),
        "decodeMs": decode_ms,
        "decodeTokens": decode_tokens,
        "tps": round(decode_tokens / (decode_ms / 1000.0), 2)
        if decode_ms > 0 and decode_tokens > 0
        else 0.0,
        "uncachedInputTokens": uncached_total,
        "cacheReadTokens": cache_read_total,
        "cacheWriteTokens": cache_write_total,
        "outputTokens": output_total,
        "totalTokens": total_tokens,
        "cacheHitPercent": _cache_hit_percent(
            uncached_total, cache_read_total, cache_write_total
        ),
        "costUsd": round(sum(s["costUsd"] for s in steps), 6),
        "contextTokens": int(
            pressure_proj.get(
                "pressureTokens",
                turns[-1]["contextTokens"] if turns else 0,
            )
        ),
        "contextWindow": int(
            pressure_proj.get(
                "contextWindow",
                current_context_window,
            )
        ),
    }
    return {
        "sessionId": session.id,
        "summary": summary,
        "turns": turns,
        "steps": steps,
        "projections": proj_values,
    }


_LLM_FETCH_TYPES = frozenset(
    {
        "request/header",
        "request/context",
        "assistant/attempt",
        "assistant/message",
        "llm/retry",
        "llm/retry-started",
        "session/title-llm-request",
    }
)


def extract_llm_fetches(session: Session, *, limit: int = 100) -> list[dict[str, Any]]:
    """Extract redacted LLM request/attempt/response fetch records from *session*."""
    rows: list[dict[str, Any]] = []
    for event in session.events:
        if event.type not in _LLM_FETCH_TYPES:
            continue
        payload = redact_mapping(event.payload)
        row: dict[str, Any] = {
            "seq": event.seq,
            "type": event.type,
            "timestamp": event.timestamp,
            "turn": payload.get("turn"),
            "step": payload.get("step"),
        }
        if event.type == "request/header":
            header = payload.get("header") or {}
            config = header.get("config") or {}
            row["provider"] = config.get("provider", "")
            row["model"] = config.get("model", "")
            row["reason"] = payload.get("reason", "")
            row["toolCount"] = len(header.get("tools") or [])
        elif event.type == "request/context":
            row["provider"] = payload.get("provider", "")
            row["model"] = payload.get("model", "")
            row["contextWindow"] = payload.get("contextWindow")
        elif event.type == "assistant/message":
            usage = payload.get("usage")
            if isinstance(usage, Mapping):
                row["usage"] = dict(usage)
            row["interrupted"] = bool(payload.get("interrupted", False))
        elif event.type in ("llm/retry", "llm/retry-started"):
            row["attempt"] = payload.get("attempt")
            row["error"] = payload.get("error")
        rows.append(row)
    if limit > 0 and len(rows) > limit:
        return rows[-limit:]
    return rows


def _turn_step(payload: Mapping[str, Any]) -> tuple[int, int] | None:
    turn = payload.get("turn")
    step = payload.get("step")
    if (
        isinstance(turn, int)
        and not isinstance(turn, bool)
        and isinstance(step, int)
        and not isinstance(step, bool)
    ):
        return (turn, step)
    return None


def _collect_fibers(ctx: Context) -> list[Any]:
    seen: set[int] = set()
    ordered: list[Any] = []

    def _visit(fiber: Any) -> None:
        fid = id(fiber)
        if fid not in seen:
            seen.add(fid)
            ordered.append(fiber)
            for child in getattr(fiber, "child_fibers", ()):
                _visit(child)

    _visit(ctx.root.fiber)
    for fiber in ctx.root.all_fibers():
        _visit(fiber)
    return ordered


def inspect_runtime_tree(ctx: Context) -> dict[str, Any]:
    """Snapshot the live Animas fiber hierarchy and provided services (redacted)."""
    fibers: list[dict[str, Any]] = []
    for fiber in _collect_fibers(ctx):
        parent = getattr(fiber, "parent_fiber", None)
        parent_uid = getattr(parent, "uid", None) if parent is not None else None
        children = [
            getattr(child, "uid", None) for child in getattr(fiber, "child_fibers", [])
        ]
        err = getattr(fiber, "error", None)
        state = getattr(fiber, "state", None)
        state_name = getattr(state, "value", str(state))
        store = getattr(fiber, "store", None)
        fibers.append(
            {
                "uid": getattr(fiber, "uid", None),
                "name": str(getattr(fiber, "name", "")),
                "state": state_name,
                "parentUid": parent_uid,
                "childUids": [c for c in children if c is not None],
                "services": sorted(store.keys()) if isinstance(store, Mapping) else [],
                "inject": list(getattr(fiber, "inject", []) or []),
                "error": str(err) if err is not None else None,
                "config": redact_mapping(getattr(fiber, "config", {})),
            }
        )
    service_map: dict[str, str] = {}
    reflect_store = getattr(getattr(ctx, "reflect", None), "store", {})
    for name, impl in reflect_store.items():
        val = getattr(impl, "value", impl)
        service_map[str(name)] = type(val).__name__
    for name, svc in getattr(ctx, "_services", {}).items():
        service_map[str(name)] = type(svc).__name__
    services = [
        {"name": name, "type": svc_type}
        for name, svc_type in sorted(service_map.items())
    ]
    return {
        "rootUid": getattr(getattr(ctx.root, "fiber", None), "uid", 0),
        "fibers": fibers,
        "services": services,
    }


__all__ = [
    "derive_session_stats_detail",
    "extract_llm_fetches",
    "inspect_runtime_tree",
    "redact_mapping",
]
