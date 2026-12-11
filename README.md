<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-dark.svg"
    />
    <source
      media="(prefers-color-scheme: light)"
      srcset="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-light.svg"
    />
    <img
      alt="Magitech"
      src="https://raw.githubusercontent.com/magitech-ai/.github/main/brand/collateral/readme-banner-light.svg"
      width="100%"
    />
  </picture>
</p>

# Magimoire (`magi`)

[![CI](https://github.com/magitech-ai/magimoire/actions/workflows/ci.yml/badge.svg)](https://github.com/magitech-ai/magimoire/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/magimoire)](https://pypi.org/project/magimoire/)
[![Python](https://img.shields.io/pypi/pyversions/magimoire)](https://pypi.org/project/magimoire/)
[![License: MIT](https://img.shields.io/pypi/l/magimoire)](LICENSE)

The composable Python agent harness and turn execution engine built on the
[`animas`](https://github.com/magitech-ai/animas) micro-kernel. It ships the
base bundle, event-sourced JSONL sessions, waterfall tool pipeline, sandboxed
shell and filesystem tools, multi-provider LLM conduit, and the `magi` CLI,
SDK, and ACP surfaces. Magimoire is the runtime substrate — not the micro-kernel
(`animas`), not the optional component marketplace
([`magirunes`](https://github.com/magitech-ai/magirunes)), and not the Web or
Desktop UI ([`magiplace`](https://github.com/magitech-ai/magiplace)).

**Status:** pre-1.0 (see `pyproject.toml` for the current version). Breaking
changes remain possible before 1.0 and are documented in per-release
[upgrade guides](docs/upgrade-guide/v0.3.0/cli-and-components/guide.md); see the
[Security Policy](https://github.com/magitech-ai/.github/blob/main/SECURITY.md)
for threat model and vulnerability reporting.

## Install

Requires Python 3.12+. Add the library with `uv`:

```sh
uv add magimoire
```

Smallest working turn in Python (offline, using the built-in mock provider):

```python
import asyncio

from magimoire import (
    MockLLMProvider,
    check_bundle_entries,
    create_harness,
    derive_messages,
)
from magimoire.llm.message import create_user_message
from magimoire.llm.service import MockLlmAdapter


async def main() -> None:
    ctx = create_harness()
    await ctx.flush()
    check_bundle_entries(ctx)
    ctx.llm.register_provider("mock", MockLLMProvider())
    ctx.llm.register_adapter(["mock"], MockLlmAdapter())

    handle = await ctx.agents.create(
        {"agentOptions": {"provider": "mock", "model": "mock"}}
    )
    agent = handle["agent"]
    agent.followup(
        create_user_message(
            content=[{"type": "text", "text": "Hello"}],
            source={"kind": "user"},
        )
    )
    await agent.when_idle()
    print(derive_messages(agent.session.events)[-1]["content"])


asyncio.run(main())
# [{'type': 'text', 'text': 'Default mock response'}]
```

Or run the `magi` launcher directly from PyPI without installing:

```sh
uvx --from magimoire magi --storage .sessions headless "Hello"
# Default mock response
```

<details>
<summary>Install persistently or from source</summary>

Install the `magi` CLI persistently from PyPI:

```sh
uv tool install magimoire
magi --version
```

From a local checkout (requires a sibling `../animas` checkout for editable
resolution in `pyproject.toml`):

```sh
git clone https://github.com/magitech-ai/animas.git
git clone https://github.com/magitech-ai/magimoire.git
cd magimoire
uv sync
uv run magi --storage .sessions headless "Hello"
```

</details>

## What you get

- **Reconstructable sessions.** Every prompt fragment, tool call, and approval
  that reaches a model is recorded in an append-only JSONL v4 session log
  (`Model-visible ⟺ Logged`) and projected deterministically via
  `derive_messages()`.
- **Declarative composition.** Every capability mounts as a reversible `animas`
  component row through layered YAML overlays (`base.yaml` → `--profile` →
  `--patch`); duplicate IDs, unknown keys, and unresolvable dependencies fail at
  boot.
- **Compaction without broken tool pairs.** History folds at verified cut points
  so compaction never severs an assistant tool call from its tool result, paired
  with automatic tool-result pruning and image offloading.
- **Complete base bundle.** Ships the 78-row default composition (`bash`,
  `read_file`, `write_file`, `edit_file`, `glob`, `grep`, background jobs,
  `todo_write`, goals, plan mode, subagents, teams, web fetch/search, and PTC
  workflows) while keeping optional extensions in
  [`magirunes`](https://github.com/magitech-ai/magirunes).
- **Provider-neutral routing.** `ctx.llm` streams through an async waterfall
  with retry, token metering, and a dormant multi-provider HTTP conduit
  (`magimoire.llm.conduit`) covering 43 provider definitions.
- **Multiple host surfaces.** Drive the same harness in-process from Python, via
  the `magi` CLI (`repl` and `headless --json`), over stdio JSON-RPC
  (`magimoire.sdk` and `magimoire.acp`), or through versioned remote host
  controllers.

## Architecture

```text
                        ┌──────────────────────────┐
                        │      Animas Context      │
                        └─────────────┬────────────┘
         ┌──────────────────┬─────────┴─────────┬──────────────────┐
         ▼                  ▼                   ▼                  ▼
    ctx.sessions        ctx.tools            ctx.llm     ctx.agents / agentLoop
  (Event-Sourced    (Waterfall Tool      (Streaming      (Multi-Step Turn
    JSONL Log)          Pipeline)          Conduit)        State Machine)
         │                  │                   │                  │
         └──────────────────┴─────────┬─────────┴──────────────────┘
                                      ▼
               ctx.system_prompt · ctx.sandbox / ctx.shell · ctx.approval
```

Nothing is hard-wired into the kernel: `create_harness()` mounts the 78-row base
bundle ([`profiles/base.yaml`](src/magimoire/profiles/base.yaml)) onto an
`animas` `Context`, exposing capability seams (`ctx.sessions`, `ctx.tools`,
`ctx.llm`, `ctx.agents`, `ctx.system_prompt`, `ctx.sandbox`, `ctx.shell`,
`ctx.approval`) with cooperative cancellation via `AbortSignal`. Ownership
follows [ADR 0022](docs/adr/0022-supersede-zero-builtin-domain-tools-base-bundle-in-harness.md)
(base bundle here, optional plugins in `magirunes`),
[ADR 0001](docs/adr/0001-event-sourced-sessions-with-compaction-seam.md)
(event-sourced sessions), and
[ADR 0025](docs/adr/0025-full-surface-parity-and-the-divergence-gate.md) (full
surface parity gate). See [Architecture](docs/architecture.md) and
[Cross-repo contracts](docs/cross-repo-contracts.md).

| Repository | Role |
| --- | --- |
| [`animas`](https://github.com/magitech-ai/animas) | Micro-kernel (`Context`, `Service`, `Fiber`, events, effects, YAML loader) |
| **`magimoire`** (this repo) | Agent harness, turn loop, base bundle, CLI, SDK, ACP, and host controllers |
| [`magirunes`](https://github.com/magitech-ai/magirunes) | Optional, on-demand, and third-party tools, providers, guards, and bridges |
| [`magiplace`](https://github.com/magitech-ai/magiplace) | NiceGUI Web (`magi-web`) and Desktop (`magi-desktop`) hosts |

## Usage

### CLI (`magi`)

Global flags precede the subcommand (`--storage DIR`, `--profile NAME|PATH`,
`--patch PATH`, `--model PROVIDER/MODEL`, `--from-default-profile NAME`). Three
boot-free inspection flags print JSON and exit without mounting:
`--dump-config`, `--dump-default-config`, and `--dump-config-schema`.

| Command | Purpose |
| --- | --- |
| `magi` / `magi repl` | Start the interactive REPL with slash commands (`/help`, `/model`, `/compact`, `/goal`) |
| `magi headless [TASK]` | Run one non-interactive turn (reads stdin if omitted or `-`; supports `--json`, `--session-id`, `--script`) |
| `magi session list\|show <id>` | List or inspect persisted JSONL session logs |
| `magi component list\|discover\|install <name>` | Inspect mounted rows, discover installed packages, or print a profile row |
| `magi plugin --profile <name> list\|add\|remove\|show [component]` | Edit a named profile's marketplace component list |

Run a turn against a configured provider (credentials are read at call time from
environment variables):

```sh
export OPENROUTER_API_KEY=...
magi --storage .sessions --model "openrouter/anthropic/claude-3.5-sonnet" headless --json "Summarize this repo"
```

### Python and protocol surfaces

- **In-process embedding:** `create_harness(storage_dir=..., profile=..., patches=...)`, `check_bundle_entries(ctx)`, `define_tool(...)`, and `derive_messages(events)` from top-level `magimoire`.
- **SDK and ACP servers:** `magimoire.sdk` (`HarnessClient`, `SdkJsonRpcServer`), `magimoire.acp` (`AcpServer`). (`MAGIMOIRE_HOME`).
- **Host controllers:** `magimoire.remote.controllers.RemoteControllers` exposes owner-gated session, workspace, terminal, settings, job, schedule, goal, and interaction methods for GUI hosts.

Full CLI flags and tool/config references live in [CLI help](docs/cli-help.md),
[Tool catalog](docs/tool-catalog.md), and [Config catalog](docs/config-catalog.md).

## Boundaries

- **Process confinement (`ctx.sandbox`, `ctx.sandboxPolicy`).** On Linux,
  `bash-sandbox` and PTC workers confine commands through `bubblewrap` (`bwrap`)
  under `read-only` or `workspace-write` (the default `MAGITECH_PERMISSION_MODE`),
  failing closed with `SANDBOX_UNAVAILABLE` if `bwrap` cannot execute;
  `danger-full-access` explicitly bypasses confinement. Windows has no ACL
  sandbox backend yet (`bash-sandbox` and `permission` presets are disabled on
  `win32`).
- **Filesystem guards.** `read_file` and `write_file` confine paths to the
  session workspace via `confined_path()`; write and edit paths enforce the
  resolved sandbox policy and versioned file-observation checks
  (`FS_SANDBOX_DENIED`, `FS_STALE_VERSION`).
- **Fail-closed approvals (`ctx.approval`).** The base bundle defaults to
  `policy: ask`. Tool calls declaring `requiresApproval` are denied as
  `unavailable` when no presenter is wired, logging paired `approval/asked` and
  `approval/decided` events. Child subagents pin approval to `never` in their
  delegation scope so they never inherit a parent's interactive approver.
- **Credentials and network.** Provider keys resolve at call time from
  environment variables or `ctx.credentials` and are never written to profiles
  or session logs. `web_fetch` makes direct HTTP(S) requests (including local or
  intranet addresses if reachable) and labels response bodies as untrusted data.
- **Non-goals and isolation.** Unsandboxed tool execution runs with the invoking
  process's OS privileges and remains susceptible to indirect prompt injection;
  isolate untrusted repositories inside a container or VM. See the organization
  [Security Policy](https://github.com/magitech-ai/.github/blob/main/SECURITY.md).

## Evidence

- **Coverage floor:** 100% statement and 100% branch coverage enforced by
  [`pyproject.toml`](pyproject.toml)
  (`--cov=magimoire --cov-branch --cov-fail-under=100`) and CI.
- **Parity ledger:** 205 DONE, 6 PARTIAL (deferred DeepSeek service-coupled rows
  with named acceptor, plus deferred-planned CUA), 0 MISSING, 0 DIVERGED, and
  9 OUT OF SCOPE across 220 ledger rows against pinned DeepSeek Harness
  `4b399c39`, verified in CI by
  [`scripts/check_parity_ledger.py`](scripts/check_parity_ledger.py) against
  [`PARITY.md`](PARITY.md).
- **Conformance and wheel proof:** v4 wire-format round-trip and fixture corpus
  records in [`docs/conformance/acc-06.md`](docs/conformance/acc-06.md); clean
  PyPI wheel verification (14/14 checks) in
  [`docs/conformance/e2e-live-report.md`](docs/conformance/e2e-live-report.md).
- **Benchmarks:** Local Python-native harness baselines (turn latency, token
  throughput, session cold-load, projection fold) with methodology and machine
  metadata in [`bench/README.md`](bench/README.md) — a local regression
  reference, not a CI threshold.

These figures are point-in-time test and conformance results for the recorded
pins, not a guarantee of defect-free or secure behavior under arbitrary
workloads.

## Documentation

Documentation lives in this repository (there is no separate docs site):

- [`AGENTS.md`](AGENTS.md) — harness invariants, base-bundle ownership, and local check commands.
- [`CONTEXT.md`](CONTEXT.md) — canonical domain vocabulary.
- [User guides](docs/user/README.md) and [Cookbook](docs/cookbook/README.md) — quickstart, providers, sessions, and worked tasks.
- [Architecture](docs/architecture.md) and [Cross-repo contracts](docs/cross-repo-contracts.md) — composition, guard ownership, and stack boundaries.
- [Subsystems](docs/subsystems/README.md) — per-service reference pages.
- [CLI help](docs/cli-help.md), [Tool catalog](docs/tool-catalog.md), and [Config catalog](docs/config-catalog.md) — shipped launcher, tool, and configuration reference.
- [Architecture Decision Records](docs/adr/) and [Release notes](docs/release-notes/v0.4.4.md) — design rationale and release history.

## Development

From the repository root (dependencies resolve from PyPI; no sibling checkout needed):

```sh
uv sync --dev
uv run python scripts/check_parity_ledger.py
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src scripts
uv run pytest -q
```

CI runs these gates on every push and pull request
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), enforcing parity
ledger sync, Ruff lint and format, strict `mypy` (`disallow_untyped_defs`), and
100% statement and branch coverage. Weekly cross-OS CI validates Linux, macOS,
and Windows ([`.github/workflows/cross-os.yml`](.github/workflows/cross-os.yml)).
Inside the Magitech workspace, run `python3 ../agents-home/scripts/check_all.py --fast`
before committing.

## Contributing

See the organization
[Contributing Guide](https://github.com/magitech-ai/.github/blob/main/CONTRIBUTING.md)
and [`AGENTS.md`](AGENTS.md). Pull requests against `main` must pass
`Test & Lint` (including 100% statement and branch coverage), counterfactual
test verification for new regression suites, and maintainer review. Report bugs
and request features in
[GitHub Issues](https://github.com/magitech-ai/magimoire/issues) using the
triage labels in [`docs/agents/triage-labels.md`](docs/agents/triage-labels.md).

## License

[MIT](LICENSE) — Copyright (c) 2026 Magitech. Upstream copyright and permission
notices (DeepSeek Harness and Pi `@earendil-works/pi-ai`) are reproduced in
[NOTICE](NOTICE).
