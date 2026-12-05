# Web/Desktop feature checklist — Magimoire vs dsh

Purpose: drive the GUI parity increments with a user-choice signal, not just a
verdict column. For each capability, Malcom and Fatima record **which system
they reached for first** when doing real work: `magi` (the Magimoire Web/Desktop
host) or `dsh` (the pinned DeepSeek Harness Web build). A blank cell means the
question has not been answered yet; it is never filled in by an agent.

The reach-for columns are human input. The Verdict column is evidence-backed by
`PARITY.md` and its executable probes. Repo, package, module and wire ids were renamed under D-043
(`magimoire`/`magirunes`/`magiplace`, `llm-conduit`); `Magimoire` is the product name.

## Increment 1 — shell crosswalk (driven by this checklist)

| # | Capability | dsh surface | magi surface | Verdict | Evidence | Malcom — which system did you reach for? (mth/dsh) | Fatima — which system did you reach for? (mth/dsh) |
|---|---|---|---|---|---|---|---|
| 1 | Sidebar navigation, Chat/Trajectory tabs, theme, session-panel toggles | `ui-sidebar`, `ui-conversation` | `nicegui_ai/mth/app.py`, `session_drawer.py` | DONE | `nicegui-ai/tests/test_mth_shell_parity.py`; counterfactually verified |  |  |
| 2 | General/Model/Preset settings and shortcuts; extra dsh pages (shell, agent loop, subagent, web search, session log) | `ui-settings-*` | `magiplace/settings_modal.py`, `magiplace/shortcuts_modal.py` | DONE | `magiplace/tests/test_settings_shortcuts_host.py`; counterfactually verified |  |  |
| 3 | Workspace files, directory picking, rich PDF/Office/image previews | `ui` file/document-preview panels | `nicegui_ai/mth/inspector_drawer.py`, `magiplace/shell_controller.py` | DONE | `magiplace/tests/test_workspace_preview_host.py`, `nicegui-ai/tests/test_mth_binary_preview.py`; counterfactually verified |  |  |
| 4 | Jobs, subagents and agent-team controls | `ui-jobs`, `ui-subagent`, `ui-agent-team` | `magiplace/shell_controller.py`, `nicegui_ai/mth/composer.py` | DONE | `magimoire/tests/unit/magimoire/remote/test_team_subagent_controllers.py`, `magiplace/tests/test_team_controls_host.py`; counterfactually verified |  |  |
| 5 | Deliverables, feedback, workflow lifecycle, recommendations, session export | `ui-deliverables`, feedback, export | `magiplace/{shell_controller,inline_views}.py` | DONE | `magimoire/tests/unit/magimoire/remote/test_recommendations.py`, `magiplace/tests/test_recommendations_host.py`, `nicegui-ai/tests/test_mth_recommendations.py`; counterfactually verified |  |  |

### Ratified divergence (not a gap)

Product branding is intentionally different: Magimoire uses the Magitech Spark
mark and parent wordmark under the endorsed-brand rules, while dsh shows its own
product identity. This is recorded as a divergence, never counted as a missing
behaviour. Repo/package/module renames and the wire-id break were completed under D-043.

## Blank template — copy for the next increment

| # | Capability | dsh surface | magi surface | Verdict | Evidence | Malcom — which system did you reach for? (mth/dsh) | Fatima — which system did you reach for? (mth/dsh) |
|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  |
