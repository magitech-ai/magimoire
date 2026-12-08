# Tools

**Source:** `tools/contracts.py`, `tools/schema.py`, `tools/pipeline.py`,
`tools/service.py`.

The tools subsystem registers model-facing tools and runs them through a scoped
three-phase waterfall. The harness owns no domain tools; all tools come from
`mth-components` components. The exhaustive list is in the
[tool catalog](../tool-catalog.md).

## Definition API

Every tool definition comes from `define_tool` in
`magimoire.tools.schema`, and the result is registered on `ctx.tools`.
Only definitions registered there appear in `ctx.tools.definitions()` and are
offered to the model.

`define_tool` validates a mapping spec into a model-visible `ToolDefinition`
carrying an `output` schema and render function, plus optional `timeoutMs`,
`requiresApproval`, `deferLoading`, presentation hooks, and concurrency flags.
The short keyword form (`name`, `description`, `parameters`, `execute`) is
normalized to the same definition with a string output schema and text renderer
for existing callers; new tools should declare the spec explicitly.

`ToolsService.register()` rejects the reserved name `run_code` and emits
`tools/change`. Guards read `requiresApproval` and `timeoutMs` from the
definition, so a tool that needs either must declare it in its spec.

## The scoped pipeline

For each tool call, `ctx.tools.execute` runs:

1. **`tools/pre-execute`** on an `exec_view` carrying the call id, name, frozen
   arguments, signal, `requiresApproval`, and optional agent/tool-set/parent.
   Decisions: `allow` (default), `deny` (requires a non-empty reason → error
   result), `cancel`, or `ask` (resolved by the approval service).
2. **`tools/execute`** around the body. The default handler dispatches the
   tool; a declared `timeoutMs` is enforced by a cooperative scoped-deadline
   guard that produces a structured `TOOL_TIMEOUT` error. A sync body with a
   declared timeout runs in a worker thread so the deadline can fire. The
   result is normalized to `{isError, value, content, meta, additionalContexts,
   concludesTurn}`.
3. **`tools/post-execute`** on `(exec_view, result)`. A decision may replace
   `content` or `value` (not both), supply advisory `additionalContexts`, or
   `block` with a `feedback` list. `additionalContexts` are merged; empty lists
   are dropped.
4. **`tools/result`** is an observe-only scoped emit; observer errors are logged
   and never escape. A durable `tool/result` event is appended with
   `surface_op="append"` and `source_event_seqs=[call_seq]`.

Waterfall listeners are scoped to the agent, so parent listeners are visible to
descendant scopes. Faults in a listener are fail-closed where appropriate.

## additionalContexts

`additionalContexts` is the advisory channel from a guard back to the model:
a list of message mappings. Batch results aggregate them and the agent loop
splices them into the next step's inbox as user-sourced messages. They never
rewrite `tool/result` content. The repeat-tool reminder uses this channel to
deliver a sourced `repeat-tool-reminder` notice at consecutive-call thresholds
`{3, 5, 8}`; it resets on a different tracked call or a new user prompt.

## Mounted guards

The default bundle mounts the approval, timeout, repeat-reminder, and
checkpoint guards as native rows. Ownership of every guard, including the
opt-in marketplace guards, is in [Guard ownership](../architecture.md#guard-ownership).
Behavior: timeout is a scoped-deadline `TOOL_TIMEOUT` enabled per tool from its
`timeoutMs`; the repeat reminder is an advisory nudge out of identical call
loops (`tools/repeat_guard.py`); checkpoint flushes the session before a
top-level body.

## Example: registering a tool

Shipped tools register a validated `ToolDefinition` with `ctx.tools.register()`.
The `bash` tool (`src/magimoire/tools/bash_tool.py`) uses the keyword form:

```python
from magimoire.tools.schema import define_tool

async def _execute(args: dict, exec_view: Any = None) -> str:
    ...

ctx.tools.register(
    define_tool(
        name="bash",
        description="Execute a bash command in a subprocess.",
        parameters={
            "command": {
                "type": "string",
                "description": "Shell command to execute",
                "required": True,
            },
            "timeout_ms": {
                "type": "integer",
                "description": "Timeout in milliseconds (default 30000)",
            },
            "cwd": {"type": "string", "description": "Optional working directory"},
        },
        execute=_execute,
    )
)
```

`todo_write` (`src/magimoire/tools/todo.py`) declares the full `output` spec — a
JSON-schema output shape plus a render — and a handler that receives
`(args, exec_view)`:

```python
ctx.tools.register(
    define_tool(
        name="todo_write",
        description="Record and update a task list ...",
        parameters={
            "todos": {
                "type": "array",
                "required": True,
                "description": "The COMPLETE task list, replacing any previous list.",
            },
        },
        output={
            "schema": {...},
            "render": lambda _args, value: [{"type": "text", "text": ...}],
        },
        execute=_execute_todo_write,
    )
)
```

The short keyword form (`name`, `description`, `parameters`, `execute`) is
normalized to the same definition with a string output schema and text renderer;
new tools should declare `output` explicitly.

Unresolved questions: none.
