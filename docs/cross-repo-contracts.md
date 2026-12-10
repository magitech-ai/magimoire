# Cross-repository contracts

The four repositories form one runtime stack. This page owns the boundaries;
each repository keeps its own source of truth for detail.

## Ownership table

| Repo | Owns | Depends on | Contract it provides | Contract it consumes |
|---|---|---|---|---|
| animas | `Context`, `Service`, `Fiber`, event modes, effects/disposers, YAML loader | — | mount / emit / waterfall / effect; profile loading | — |
| magimoire | runtime composition, turn loop, sessions, config-layer resolution, native guards, **all dsh base-bundle tools and services** | animas | `ctx.sessions`, `ctx.tools`, `ctx.llm`, `ctx.agents`, `ctx.agentLoop`, `ctx.goals`, `ctx.layers`; base-bundle tool rows; native guard seams | animas kernel primitives |
| magirunes | optional, on-demand, and third-party tools, providers, guards, bridges | animas + harness | `apply(ctx, config)` components via `magitech.components` / `index.json` | harness service seams (`ctx.tools`, `ctx.llm`, `ctx.compaction`) |
| magiplace | Web and Desktop hosts (`magi-web`, `magi-desktop`) and desktop packaging | harness + `nicegui-ai` | versioned, fail-closed `HostContract` with explicit `Principal`; AG-UI event projection | harness `RemoteControllers`, `nicegui_ai.mth` component layer, `magirunes` marketplace |

Ownership is mechanical, not taste: anything mounted by dsh's
`packages/bundle/base/cordis.patch.yml` belongs to `magimoire`; anything
shipped as an optional, on-demand, or third-party bundle belongs to
`magirunes`. [ADR 0022](adr/0022-supersede-zero-builtin-domain-tools-base-bundle-in-harness.md)
records the decision; [PARITY.md](../PARITY.md) carries the per-row evidence.

## What is mounted by default

The shipped row list is [`profiles/base.yaml`](../src/magimoire/profiles/base.yaml).
The canonical guard owner is the
[Guard ownership table](architecture.md#guard-ownership). Marketplace components
are opt-in: discover them with `magi component discover` and add the printed row
to a profile.

## Where a change belongs

One concern per repo; source outranks docs; PR order is harness first, plugins
second when both are touched.

## Versioning and install

`animas` is at `2.2.0`; magimoire is at `0.4.2`, magirunes at `0.4.1`,
magiplace at `0.2.6`, and nicegui-ai at `0.4.6`. The runtime packages declare
`animas>=2.1,<3` and resolve stack siblings from PyPI — local, CI, and
consumer installs all use the published wheels.

## Repository references

- [animas guidance](https://github.com/magitech-ai/animas) and its `AGENTS.md`
- [harness guidance](AGENTS.md) and [architecture](architecture.md)
- [magiplace guidance](https://github.com/magitech-ai/magiplace)
- [magirunes guidance](https://github.com/magitech-ai/magirunes) and its `AGENTS.md`

Unresolved questions: none.
