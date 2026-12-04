# Magimoire architecture

This document is an ordered map of the runtime. It names the composition
boundary, the kernel, the turn loop, the capability seams, and the extension
points. It does not define types or per-service detail: see
[subsystems/](subsystems/README.md) for a subsystem's surface, semantics, and
examples, and the [catalogs](tool-catalog.md) for the shipped surface. For the
three-repository boundary and contracts, see [cross-repo contracts](cross-repo-contracts.md).

Source of truth: the mounted rows in
[`profiles/base.yaml`](../src/magimoire/profiles/base.yaml), the
composition in [`__init__.py`](../src/magimoire/__init__.py), and the
decision records in [adr/](adr/).

## Animas and the Context

The harness is built on the `animas` micro-kernel. A `Context` is the root
object; services are mounted on it as rows and addressed as attributes such as
`ctx.sessions`, `ctx.tools`, `ctx.llm`, and `ctx.agents` / `ctx.agentLoop`. Animas supplies the
event bus (observers, waterfalls, scoped emit), the effect/disposer registry,
and fiber-local context. Sessions are the durable substrate; the kernel is not a
persistence layer.

**[Python]** The Python runtime builds on the Animas micro-kernel; see
`animas`. The seam vocabulary (mount, emit, waterfall, dispose) is equivalent;
the package name is not. See [adr/0001](adr/0001-event-sourced-sessions-with-compaction-seam.md).

## Profiles and bundles

A profile is a declarative bundle of component rows. `create_harness()`
(`__init__.py`) composes a run in this order:

1. Create a bare `Context`.
2. Compute the interpolation environment, setting or clearing
   `MAGITECH_SESSIONS_DIR` from the caller's `storage_dir`.
3. Install the loader with the shipped base bundle
   [`profiles/base.yaml`](../src/magimoire/profiles/base.yaml).
4. Run an optional `prepare(ctx)` hook.
5. Load the base rows; if a `profile` argument was supplied, merge its rows over
   the base rows with `profiles/merge.py`, then merge each `patches` entry in
   order.
6. `flush()` the context so mounted services and components initialize.

Merge semantics: a known row id overlays the base row's keys in place; an
unknown id appends a new row. Duplicate ids, non-string ids, and rows without a
resolvable `name` fail at boot — there is no silent fallback. See
[adr/0005](adr/0005-profile-bootstrapping-and-decoupled-cli.md) and the
[config catalog](config-catalog.md).

**[Python]** The reference uses a CLI `--patch` chain. This runtime resolves
composition overlays as shipped base bundle → `--profile` → each `--patch` in
argv order, all through the same id-keyed row merge. "Overlay" here is distinct
from the four-tier config layers resolved by `ctx.layers` and from the prompt
scaffolding layers of [adr/0007](adr/0007-two-layer-invariant-prompt-scaffolding.md).

## Composition of the default bundle

The default bundle mounts, in dependency order:

| Concern | Seam | Subsystem |
|---|---|---|
| Prompt scaffolding | `ctx.system_prompt` | [system-prompt](subsystems/system-prompt.md) |
| Tool catalogue and pipeline | `ctx.tools` | [tools](subsystems/tools.md) |
| Native tool executor | mounted plugin | [tools](subsystems/tools.md) |
| Model streaming and routing | `ctx.llm` | [llm](subsystems/llm.md) |
| Filesystem and observation | `ctx.fs` | [filesystem](subsystems/filesystem.md) |
| Subprocess and shell | mounted executors | [shell-and-subprocess](subsystems/shell-and-subprocess.md) |
| Context service | `ctx.context` | [context](subsystems/context.md) |
| Compaction and pruning | `ctx.compaction` | [compaction](subsystems/compaction.md) |
| Background jobs | `ctx.jobs` | [jobs](subsystems/jobs.md) |
| Working directory | `ctx.workingDirectory` | [sessions](subsystems/sessions.md) |
| Approval policy | `ctx.approval` | [approval](subsystems/approval.md) |
| Config-layer and component registry | `ctx.layers`, `ctx.components` | [configuration](subsystems/configuration.md) |
| Session log, persistence, projections | `ctx.sessions` | [sessions](subsystems/sessions.md) |
| Retry and token metering | mounted plugins | [llm](subsystems/llm.md) |
| Agent registry and loop | `ctx.agents`, `ctx.agentLoop` | [agent-loop](subsystems/agent-loop.md) |
| Same-session goals | `ctx.goals` | [adr/0022](adr/0022-supersede-zero-builtin-domain-tools-base-bundle-in-harness.md) |
| Repeat/timeout guards | native rows in `base.yaml` | [tools](subsystems/tools.md) |
| Base-bundle tools (`bash`, fs, fs-search, jobs, todo, goal) | native rows in `base.yaml` | [tool catalog](tool-catalog.md) |

Ownership follows the reference's base bundle (ADR 0022): every tool in dsh's
`packages/bundle/base/cordis.patch.yml` ships and is mounted here; optional,
on-demand, and third-party tools stay in `mth-components`. ADR 0002's
"zero built-in domain tools" and ADR 0012's narrow Tier 1 exception are
superseded by [ADR 0022](adr/0022-supersede-zero-builtin-domain-tools-base-bundle-in-harness.md);
their bodies remain as history.

## Guard ownership

This is the single source of truth for which implementation owns each guard.
"Native" means a row in [`profiles/base.yaml`](../src/magimoire/profiles/base.yaml)
shipped by this repository; "marketplace" means an opt-in `mth-components`
component, not mounted by the default bundle.

| Guard | Canonical implementation | Default-mounted | Home |
|---|---|---|---|
| Approval | Native `approval` service + `approval-guard` row (`magimoire.approval.guard:apply`) | Yes (`policy: ask`) | [approval](subsystems/approval.md) |
| Repeat reminder | Native `repeat-tool-reminder-guard` row (`magimoire.tools.repeat_guard:apply`, `thresholds: [3, 5, 8]`) | Yes | [tools](subsystems/tools.md) |
| Timeout | Native `timeout-policy-guard` row (`magimoire.tools.timeout_guard:apply`) | Yes | [tools](subsystems/tools.md), [context](subsystems/context.md) |
| Checkpoint | Native `session-checkpoint-policy` row (`magimoire.session.checkpoint_policy:apply`) | Yes | [sessions](subsystems/sessions.md) |
| Workspace trust | Marketplace `guards/trust` (`workspace-trust-gate`) | No | [approval](subsystems/approval.md#trust-and-workspace-gates) |
| Compaction | Marketplace `guards/compaction` (`compaction-guard`); native `ctx.compaction` service is mounted separately | Guard: no; service: yes | [compaction](subsystems/compaction.md) |
| Output truncation | Marketplace `guards/truncation` (`truncation-guard`) | No | [shell and subprocess](subsystems/shell-and-subprocess.md) |
| Goal mutation | Native `goals` service + `tool-goal` row (`magimoire.goal.tools:apply`) | Yes | [tool catalog](tool-catalog.md) |
| Todo list | Native `tool-todo` row (`magimoire.tools.todo:apply`) | Yes | [tool catalog](tool-catalog.md) |
| Job control | Native `tool-jobs` row (`magimoire.tools.jobs:apply`) | Yes | [tool catalog](tool-catalog.md) |

The `mth-components` catalog also lists `approval-guard`, `repeat-tool-reminder`,
and `timeout-policy`. Those are non-canonical duplicates of the native rows
above; do not mount them in place of the native rows. ADR 0002, ADR 0009, and
ADR 0011 record the original placement decision; this table records current
ownership.

## The turn loop

A turn begins with user input and resolves through reasoning, tool calls, and a
model response. The loop (`agent/react_loop.py`) drives these steps:

1. `agent/pre-step` — per-step waterfall; checkpoint and compaction listeners
   observe it. User-sourced inbox entries become `user/message` events.
2. `agent/request` — waterfall around the model request. Switching provider or
   reasoning effort here fails loudly.
3. `llm/stream` — waterfall around the provider stream; middleware may replace
   the stream. Checkpoint flush happens before the stream body.
4. Tool batches — `ctx.tools.execute` runs the scoped `tools/pre-execute`,
   `tools/execute`, and `tools/post-execute` waterfalls and the observe-only
   `tools/result` emit. Batch `additionalContexts` are spliced into the next
   step's inbox (advisory; tool/result content is never rewritten).
5. `agent/assistant-stream`, `agent/turn-stopping`, `agent/request-error` —
   the remaining agent events.

See [adr/0003](adr/0003-cooperative-cancellation-via-abort-signal.md),
[adr/0006](adr/0006-asynchronous-generator-model-streaming-protocol.md), and
[adr/0007](adr/0007-two-layer-invariant-prompt-scaffolding.md).

## Session log and projection

The session log is an append-only sequence of typed events. A small set of
surface types (`system/message`, `developer/message`, `user/message`,
`assistant/message`, `tool/result`) carry `append` or `replace` operations that
fold into the model-visible message list (`derive_messages`). Everything else
is log-only audit detail. Compaction writes a `user/message` surface `replace`
so the derived transcript actually changes. The stored format is a frozen
adjacent chain v0→v1→v2→v3→v4; corrupt or foreign logs are refused, never
silently repaired. See [sessions](subsystems/sessions.md) and
[compaction](subsystems/compaction.md).

## Capability seams and extension points

Behavior is added at a seam, not by editing the kernel:

- **Mount a component** via a profile row (a service class or an `apply` plugin).
  Registrations are effects: return a disposer and clean up fully.
- **Observe an event** with `ctx.on(event, listener)`; observers cannot veto.
- **Wrap a waterfall** with `ctx.on(event, listener, mode=WATERFALL)`; a listener
  calls `next(...)` to continue and may replace the result or decision.
- **Register a tool** on `ctx.tools`; domain tools live in `mth-components`.
- **Register a projection** on the session projection registry.
- **Register a compaction engine or pruner** on `ctx.compaction`.

Fail loudly on misconfiguration: unknown config keys, duplicate registrations,
and unresolvable dependencies raise at boot.

## Where new behavior goes

| Want to… | Add it in… |
|---|---|
| Change what the model sees each step | system-prompt section or projection |
| Gate or annotate a tool call | a `tools/*` waterfall listener (guard) |
| Add a durable fact about a turn | a session event type with an owner |
| Change derived history | a surface op on a surface event type |
| Add a base-bundle capability | a tool row in `src/magimoire/` mounted by `base.yaml` |
| Add an optional/third-party capability | an `mth-components` tool component |
| Introduce a config knob | the owning service, with a shipped default in the config catalog |

Unresolved questions: none.
