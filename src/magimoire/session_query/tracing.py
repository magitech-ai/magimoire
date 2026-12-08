"""One-shot session lineage and event relationship tracing.
Session lineage reads the corpus once and walks parents and descendant
trees deterministically. Event traces follow positional replacers to the
final node while keeping cited-source links non-transitive.
Reference: ``packages/session-query/session-query/src/tracing.ts``.
"""

from __future__ import annotations

from typing import Any

from magimoire.session.events import SessionEvent
from magimoire.session_query.errors import (
    invalid_lineage,
    session_not_found,
)
from magimoire.session_query.types import (
    SessionEventRecord,
    SessionEventTrace,
    SessionEventTraceObservation,
    SessionHeader,
    SessionId,
    SessionLineageNode,
    SessionLineageTrace,
    SessionRecord,
)

__all__ = [
    "trace_event",
    "trace_session",
]


def trace_session(
    session_id: str,
    get_record: Any,
    get_parent_id: Any,
    get_children: Any,
) -> SessionLineageTrace:
    """Trace known ancestry and descendants from one corpus observation.
    Args:
        session_id: Logical session id to trace.
        get_record: Callable(session_id) -> SessionRecord | None.
        get_parent_id: Callable(session_id) -> str | None.
        get_children: Callable(session_id) -> list[SessionRecord].
    Returns a complete lineage or the first parent that could not be
    resolved.
    Raises:
        SessionQueryError: when the target is absent or ancestry cycles.
    """
    target = get_record(session_id)
    if target is None:
        raise session_not_found(session_id)
    # Walk parents from immediate outward, detecting cycles.
    ancestors: list[SessionRecord] = []
    seen: set[str] = {session_id}
    current: str | None = session_id
    complete = True
    unresolved_parent_id: SessionId | None = None
    root_record: SessionRecord | None = None
    while (
        current is not None
    ):  # pragma: no cover - unreachable exit: current is never None (parent exhaustion breaks)
        parent_id = get_parent_id(current)
        if parent_id is None:
            break
        if parent_id in seen:
            raise invalid_lineage(
                f"session lineage cycles at {parent_id} for {session_id}"
            )
        seen.add(parent_id)
        parent = get_record(parent_id)
        if parent is None:
            complete = False
            unresolved_parent_id = parent_id
            break
        ancestors.append(parent)
        root_record = parent
        current = parent_id

    # Build descendant trees recursively from direct children.
    def build_children(
        parent_id: str,
    ) -> list[SessionLineageNode]:
        children = get_children(parent_id)
        nodes: list[SessionLineageNode] = []
        for child in children:
            cid = child["header"]["id"]
            nodes.append(
                {
                    "session": child,
                    "descendants": build_children(cid),
                }
            )
        return nodes

    descendants = build_children(session_id)
    trace: SessionLineageTrace = {
        "target": target,
        "ancestors": ancestors,
        "descendants": descendants,
    }
    if complete:
        trace["complete"] = True
        trace["root"] = root_record if root_record is not None else target
    else:
        trace["complete"] = False
        trace["unresolvedParentId"] = unresolved_parent_id
    return trace


def trace_event(
    session_id: str,
    seq: int,
    events: list[SessionEvent],
    get_record: Any,
) -> SessionEventTraceObservation:
    """Trace one event's direct positional replacements and cited source events.
    Args:
        session_id: Target session id.
        seq: Target event seq.
        events: Complete raw event log for the session.
        get_record: Callable(session_id) -> SessionRecord | None (for
            the session header in the observation).
    Returns source header, direct links, and the target's positional
    replacement chain.
    Raises:
        SessionQueryError: when the target is absent or surface
        / source-event validation fails.
    """
    if seq < 0 or seq >= len(events):
        raise invalid_lineage(
            f"event seq {seq} out of range [0, {len(events)}) for session {session_id}"
        )
    target_event = events[seq]
    target_record: SessionEventRecord = {
        "sessionId": session_id,
        "seq": target_event.seq,
        "type": target_event.type,
        "time": int(target_event.timestamp * 1000),
        "surface": "current",
    }
    # Build a map of replace operations: startSeq -> replace event
    replaces_by_start: dict[int, SessionEvent] = {}
    replaces_by_end: dict[int, SessionEvent] = {}
    for event in events:
        if event.surface_op is None:
            continue
        op: str | dict[str, Any] | None = event.surface_op
        if isinstance(op, dict) and op.get("op") == "replace":
            start = op.get("startSeq")
            end = op.get("endSeq")
            if isinstance(start, int) and isinstance(end, int):
                replaces_by_start[start] = event
                replaces_by_end[end] = event
    # Find what replaced the target event (if any)
    replaced_by: int | None = None
    replacement_chain: list[int] = []
    replaced_event_seqs: list[int] = []
    source_event_seqs: list[int] = []
    derived_event_seqs: list[int] = []
    if seq in replaces_by_start:
        replacer = replaces_by_start[seq]
        replaced_by = replacer.seq
        # Follow the chain: this replacer is itself replaced by another
        current_replacer_seq = replacer.seq
        while current_replacer_seq in replaces_by_start:
            next_replacer = replaces_by_start[current_replacer_seq]
            replacement_chain.append(next_replacer.seq)
            current_replacer_seq = next_replacer.seq
        # Collect all seqs removed by this replace chain
        removed: set[int] = set()
        chain_event = replacer
        while True:
            op = chain_event.surface_op
            if (
                isinstance(op, dict) and op.get("op") == "replace"
            ):  # pragma: no cover - unreachable False: chain events are registered replace ops
                start = op.get("startSeq")
                end = op.get("endSeq")
                if (
                    isinstance(start, int) and isinstance(end, int)
                ):  # pragma: no cover - unreachable False: bounds validated when registered
                    for s in range(start, end + 1):
                        removed.add(s)
            next_seq = chain_event.seq
            if next_seq in replaces_by_start:
                chain_event = replaces_by_start[next_seq]
            else:
                break
        replaced_event_seqs = sorted(removed)
    # Source events cited by the target
    if target_event.source_event_seqs:
        source_event_seqs = list(target_event.source_event_seqs)
    # Later events that directly cite the target as a source
    for event in events:
        if event.source_event_seqs and seq in event.source_event_seqs:
            derived_event_seqs.append(event.seq)
    trace: SessionEventTrace = {
        "target": target_record,
        "replacedBy": replaced_by,
        "replacementChain": replacement_chain,
        "replacedEventSeqs": replaced_event_seqs,
        "sourceEventSeqs": source_event_seqs,
        "derivedEventSeqs": derived_event_seqs,
    }
    # Attach session header from the observation
    record = get_record(session_id)
    session_header: SessionHeader | None = None
    if record is not None:
        session_header = record.get("header")
    observation: SessionEventTraceObservation = {
        **trace,
    }
    if session_header is not None:
        observation["session"] = session_header
    return observation
