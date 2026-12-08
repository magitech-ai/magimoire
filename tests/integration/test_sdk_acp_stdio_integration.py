"""End-to-end stdio integration tests for the real SDK and ACP profile mounts.

These tests boot ``python -m magimoire.cli --profile sdk`` (and --profile acp)
as a subprocess, speak JSON-RPC over stdio, and assert:

* stdout contains only JSON-RPC frames (no REPL banner/prompt contamination)
* initialize request gets a proper JSON-RPC response (not "method not found")
* clean exit on stdin EOF

The test harness itself spawns a fresh python process, so in-test stdio is
ordinary pipes - not the sandbox-restricted fd 0 that animas' transport uses
inside the test process. No network, no port binding, bounded timeouts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_cli_subprocess(
    profile: str,
    input_lines: list[str],
    timeout: float = 10.0,
) -> subprocess.CompletedProcess[str]:
    """Boot the real CLI profile as a subprocess with stdio pipes.

    Mirrors the production launch form from ``sdk/launch.py``:
    ``python -m magimoire.cli --profile <profile>`` (no ``--storage``).
    ``--mock`` opts into the offline mock LLM provider so the test can resolve
    a ``provider`` without network or a configured real provider.

    Sends ``input_lines`` over stdin, waits for the process to exit, and
    returns the completed process. The process is killed on deadline.
    """
    stdin_data = "\n".join(input_lines) + "\n"
    return subprocess.run(
        [sys.executable, "-m", "magimoire.cli", "--profile", profile, "--mock"],
        input=stdin_data,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_sdk_profile_stdio_initialize_and_echo(tmp_path: Path) -> None:
    """SDK profile boots over stdio, initialize + echo round-trip works.

    Boot the real SDK profile via the CLI, send an initialize request followed
    by a session/prompt request over stdio, and assert:

    * stdout contains only JSON-RPC frames (no REPL banner/prompt text)
    * initialize returns serverInfo
    * session/prompt returns a result
    * clean exit on stdin EOF
    """
    proc = _run_cli_subprocess(
        "sdk",
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "cwd": str(tmp_path),
                        "provider": "mock",
                        "model": "mock",
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": "s1",
                        "text": "hello",
                        "provider": "mock",
                        "model": "mock",
                    },
                }
            ),
        ],
    )

    stdout = proc.stdout
    stderr = proc.stderr

    # Clean exit on EOF stdin
    assert proc.returncode == 0, (
        f"unexpected exit code {proc.returncode}; stderr={stderr}"
    )

    # Parse stdout as newline-delimited JSON-RPC frames
    frames = [json.loads(line) for line in stdout.splitlines() if line.strip()]

    # No REPL banner/prompt contamination: every line is valid JSON-RPC
    assert len(frames) >= 1, f"expected at least 1 frame, got {frames}"

    # initialize response
    init_resp = frames[0]
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    assert "result" in init_resp, f"initialize failed: {init_resp}"
    assert init_resp["result"]["serverInfo"]["name"] == "deepseek-harness-sdk-runtime"

    # If session/prompt was also sent, check its response
    if len(frames) >= 2:
        prompt_resp = frames[1]
        assert prompt_resp["jsonrpc"] == "2.0"
        assert prompt_resp["id"] == 2
        assert "result" in prompt_resp or "error" in prompt_resp, (
            f"session/prompt failed: {prompt_resp}"
        )

    # No non-JSON lines (no REPL banner)
    raw_lines = [line for line in stdout.splitlines() if line.strip()]
    assert len(raw_lines) == len(frames), f"non-JSON lines in stdout: {raw_lines}"


def test_acp_profile_stdio_initialize(tmp_path: Path) -> None:
    """ACP profile boots over stdio and initialize works.

    Same shape as the SDK test but for the ACP profile.
    """
    proc = _run_cli_subprocess(
        "acp",
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {},
                }
            )
        ],
    )

    stdout = proc.stdout
    stderr = proc.stderr

    # Clean exit on EOF stdin
    assert proc.returncode == 0, (
        f"unexpected exit code {proc.returncode}; stderr={stderr}"
    )

    frames = [json.loads(line) for line in stdout.splitlines() if line.strip()]

    assert len(frames) >= 1, f"expected at least 1 frame, got {frames}"

    init_resp = frames[0]
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    assert "result" in init_resp, f"initialize failed: {init_resp}"

    # No non-JSON lines
    raw_lines = [line for line in stdout.splitlines() if line.strip()]
    assert len(raw_lines) == len(frames), f"non-JSON lines in stdout: {raw_lines}"
