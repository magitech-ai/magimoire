"""Probes for the owner-gated account host methods (issue #168)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from magimoire import create_harness
from magimoire.remote.controllers import RemoteControllers

OWNER = {"principal": {"kind": "owner", "id": "web"}}
GUEST = {"principal": {"kind": "guest", "id": "viewer"}}
VIEW = {"sub": "user_123", "email": "jev@intelligence.ai", "name": "Jev"}


class _Account:
    def __init__(self) -> None:
        self.view_result: dict[str, Any] | None = dict(VIEW)
        self.calls: list[tuple[str, Any]] = []

    def view(self) -> dict[str, Any] | None:
        self.calls.append(("view", None))
        return dict(self.view_result) if self.view_result is not None else None

    def authorization_url(self, state: str, remember: bool = True) -> str:
        self.calls.append(("authorization_url", (state, remember)))
        return f"https://issuer.example/authorize?state={state}"

    def complete(self, state: str, code: str) -> dict[str, Any]:
        self.calls.append(("complete", (state, code)))
        return dict(VIEW)

    def refresh(self) -> dict[str, Any]:
        self.calls.append(("refresh", None))
        return dict(VIEW)

    def sign_out(self) -> None:
        self.calls.append(("sign_out", None))
        self.view_result = None


@pytest.fixture
async def ctx(tmp_path: Path) -> Any:
    harness = create_harness(storage_dir=tmp_path)
    await harness.flush()
    return harness


async def _controllers(ctx: Any, account: _Account | None = None) -> RemoteControllers:
    if account is not None:
        ctx.provide("oidcAccount", account)
    return RemoteControllers(ctx)


@pytest.mark.asyncio
async def test_status_reports_signed_in_and_signed_out(ctx: Any) -> None:
    account = _Account()
    controllers = await _controllers(ctx, account)
    status = await controllers.call("account/status", OWNER)
    assert status == {"configured": True, "signedIn": True, "account": VIEW}
    account.view_result = None
    status = await controllers.call("account/status", OWNER)
    assert status == {"configured": True, "signedIn": False, "account": None}


@pytest.mark.asyncio
async def test_status_without_provider_fails_closed(ctx: Any) -> None:
    controllers = await _controllers(ctx)
    assert await controllers.call("account/status", OWNER) == {
        "configured": False,
        "signedIn": False,
        "account": None,
    }
    with pytest.raises(RuntimeError, match="identity provider is not configured"):
        await controllers.call("account/authorizeUrl", {**OWNER, "state": "s"})


@pytest.mark.asyncio
async def test_authorize_complete_refresh_and_sign_out(ctx: Any) -> None:
    account = _Account()
    controllers = await _controllers(ctx, account)
    url = await controllers.call(
        "account/authorizeUrl", {**OWNER, "state": "s1", "remember": False}
    )
    assert url == {"url": "https://issuer.example/authorize?state=s1"}
    assert await controllers.call(
        "account/complete", {**OWNER, "state": "s1", "code": "c1"}
    ) == {"account": VIEW}
    assert await controllers.call("account/refresh", OWNER) == {"account": VIEW}
    assert await controllers.call("account/signOut", OWNER) == {"signedIn": False}
    assert [name for name, _ in account.calls] == [
        "authorization_url",
        "complete",
        "refresh",
        "sign_out",
    ]


@pytest.mark.asyncio
async def test_account_methods_reject_guests(ctx: Any) -> None:
    controllers = await _controllers(ctx, _Account())
    for method in (
        "account/status",
        "account/authorizeUrl",
        "account/complete",
        "account/refresh",
        "account/signOut",
    ):
        with pytest.raises(PermissionError, match="owner principal"):
            await controllers.call(method, GUEST)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "message"),
    [
        ("account/authorizeUrl", {}, "state must be a string"),
        ("account/complete", {}, "state must be a string"),
        ("account/complete", {"state": "s"}, "code must be a string"),
    ],
)
async def test_account_methods_validate_params(
    ctx: Any, method: str, params: dict[str, Any], message: str
) -> None:
    controllers = await _controllers(ctx, _Account())
    with pytest.raises(ValueError, match=message):
        await controllers.call(method, {**OWNER, **params})


@pytest.mark.asyncio
async def test_capability_flag_tracks_mounted_provider(ctx: Any) -> None:
    controllers = await _controllers(ctx)
    assert (await controllers.call("host/capabilities", OWNER))["account"] is False
    controllers = await _controllers(ctx, _Account())
    assert (await controllers.call("host/capabilities", OWNER))["account"] is True


@pytest.mark.asyncio
async def test_authorize_url_defaults_to_remember_and_validates(ctx: Any) -> None:
    account = _Account()
    controllers = await _controllers(ctx, account)
    await controllers.call("account/authorizeUrl", {**OWNER, "state": "s2"})
    assert ("authorization_url", ("s2", True)) in account.calls
    with pytest.raises(TypeError, match="remember must be a bool"):
        await controllers.call(
            "account/authorizeUrl", {**OWNER, "state": "s3", "remember": "yes"}
        )
