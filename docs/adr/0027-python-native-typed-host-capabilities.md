# 0027. Python-native typed host capabilities supersede the tytert artifacts

Date: 2026-11-30
Status: accepted (user decision)
Supersedes: nothing; closes the capability substitution for PARITY rows 9–12 under ADR 0025 decision 4

## Context

ADR 0025 decision 4 admitted four rows as capability substitutions: row 9
`typert` (TypeScript/Cordis type-graph runtime), row 10 `typert-loader`
(build-time schema generation), row 11 `typert-gateway` (typed RPC gateway), and
row 12 `remote-access` (single-owner fail-closed principal seam). Their PARITY
notes correctly refused to claim DONE: the rows name TypeScript artifacts, but
the port uses Python and `animas`, so a literal port would reimplement a build
pipeline that has no runtime meaning here.

A capability audit confirms the observable capabilities are present and probed:

| Row | dsh artifact capability | Python/animas implementation | Executable probe |
|---|---|---|---|
| 9 | Type-graph descriptors and validation of tool/host inputs | `src/magitech_harness/tools/schema.py` typed tool schemas and validation | `tests/unit/magitech_harness/tools/test_schema.py`, `tests/unit/magitech_harness/tools/test_json_schema.py` |
| 10 | Build-time schema generation from the type graph | Python static type annotations plus runtime schema derivation; controller behavior is the parity target | `tests/unit/magitech_harness/remote/test_controllers.py` |
| 11 | Typed RPC descriptors and stream multiplexing | `src/magitech_harness/sdk/protocol.py`, `src/magitech_harness/sdk/server.py`, `src/magitech_harness/remote/controllers.py`, NiceGUI transport in `magitech-ui` | `tests/unit/magitech_harness/sdk/test_protocol.py`, `test_server.py`, `test_sdk_fidelity_rows.py`, `test_sdk_fidelity_rows3.py` |
| 12 | Fail-closed, single-owner remote principal | `_require_owner` gate and method routing in `src/magitech_harness/remote/controllers.py` | `tests/unit/magitech_harness/remote/test_controllers.py`, `tests/unit/magitech_harness/remote/test_advanced_controllers.py` |

No user-visible capability in those artifacts is missing: tools are typed and
validated, RPC frames are typed and versioned in the SDK protocol, and remote
calls are routed through one versioned host API that rejects non-owner
principals. There is no `typert` runtime to install, configure or operate in a
Python composition, so there is no product surface to port.

## Decision

1. Rows 9–12 are redefined as **capability-equivalent** rather than
   artifact-equivalent. They become DONE on the strength of the implementations
   and probes above; ADR 0025 decision 4 already defines this as the parity
   target for them.
2. No Python reimplementation of the TypeScript type graph, its loader or its
   gateway is authorized. Adding one would create an unused substrate with no
   mounted consumer and would violate the workspace no-dead-code law.
3. A future genuine capability gap found by comparison becomes a new, narrowly
   scoped row with its own probe. It does not retroactively reopen rows 9–12.

## Consequences

- The ledger moves from 174 DONE / 14 PARTIAL to 178 DONE / 10 PARTIAL.
- The deferred-rows table no longer lists 9–12.
- Behavior is unchanged for users: the versioned Python host API and its
  owner guard were already the surfaces Web, Desktop, SDK and ACP consume.
