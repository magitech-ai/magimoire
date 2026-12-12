"""Workspace search parity with dsh file-reference-local ranking."""

from __future__ import annotations

from pathlib import Path

import pytest
from animas import Context

from magimoire.fs.local import LocalFileSystem


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text("x", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x", encoding="utf-8")
    (tmp_path / "src" / "utils").mkdir()
    (tmp_path / "src" / "utils" / "helper.py").write_text("x", encoding="utf-8")
    (tmp_path / "srcfile.txt").write_text("x", encoding="utf-8")
    (tmp_path / "node_modules" / "dep").mkdir(parents=True)
    (tmp_path / "node_modules" / "dep" / "index.js").write_text("x", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.txt").write_text("x", encoding="utf-8")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "bundle.js").write_text("x", encoding="utf-8")
    return tmp_path


async def _search(root: Path, query: str) -> list[dict]:
    ctx = Context()
    ctx.use(LocalFileSystem, {"cwd": str(root)})
    await ctx.flush()
    fs: LocalFileSystem = ctx.fs
    return await fs.search_workspace(await fs.resolve("."), query)


@pytest.mark.asyncio
async def test_empty_query_lists_root_ranked(root: Path) -> None:
    entries = await _search(root, "")
    paths = [e["path"] for e in entries]
    # Directories rank first at score 0; dotfiles and excluded dirs hidden.
    assert paths[0] == "src"
    assert "README.md" in paths
    assert "srcfile.txt" in paths
    assert not any(p.startswith(".") for p in paths)
    assert not any(p.startswith("node_modules") for p in paths)
    assert not any(p.startswith("dist") for p in paths)


@pytest.mark.asyncio
async def test_bare_query_fuzzy_ranks_exact_name_first(root: Path) -> None:
    entries = await _search(root, "src")
    paths = [e["path"] for e in entries]
    assert paths[0] == "src"
    assert "srcfile.txt" in paths
    assert "src/main.py" in paths
    assert all(not p.startswith("node_modules") for p in paths)


@pytest.mark.asyncio
async def test_bare_query_subsequence_matches(root: Path) -> None:
    entries = await _search(root, "hlp")
    paths = [e["path"] for e in entries]
    assert "src/utils/helper.py" in paths


@pytest.mark.asyncio
async def test_bare_query_hides_dot_segments_unless_dot_query(root: Path) -> None:
    entries = await _search(root, "secret")
    assert [e["path"] for e in entries] == []
    dotted = await _search(root, ".hidden/secret")
    assert [e["path"] for e in dotted] == [".hidden/secret.txt"]


@pytest.mark.asyncio
async def test_directory_query_lists_inside_dir(root: Path) -> None:
    entries = await _search(root, "src/")
    paths = [e["path"] for e in entries]
    assert paths[0] == "src/utils"
    assert "src/main.py" in paths
    filtered = await _search(root, "src/ut")
    assert [e["path"] for e in filtered] == ["src/utils"]


@pytest.mark.asyncio
async def test_excluded_and_escaping_directories_yield_nothing(root: Path) -> None:
    assert await _search(root, "node_modules/dep/") == []
    assert await _search(root, "../outside") == []
    assert await _search(root, "dist/") == []


@pytest.mark.asyncio
async def test_symlink_directory_escape_rejected(root: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-target"
    outside.mkdir(exist_ok=True)
    (outside / "loot.txt").write_text("x", encoding="utf-8")
    (root / "link").symlink_to(outside, target_is_directory=True)
    assert await _search(root, "link/") == []
    bare = await _search(root, "loot")
    assert all(not e["path"].startswith("link") for e in bare)


@pytest.mark.asyncio
async def test_path_substring_branch_ranks(root: Path) -> None:
    (root / "axb").mkdir()
    (root / "axb" / "c.py").write_text("x", encoding="utf-8")
    entries = await _search(root, "xb")
    assert "axb/c.py" in [e["path"] for e in entries]


@pytest.mark.asyncio
async def test_directory_listing_skips_symlink_entries(root: Path) -> None:
    (root / "linked.py").symlink_to(root / "README.md")
    entries = await _search(root, "")
    assert "linked.py" not in [e["path"] for e in entries]


@pytest.mark.asyncio
async def test_unreadable_root_propagates(tmp_path: Path) -> None:
    ctx = Context()
    ctx.use(LocalFileSystem, {"cwd": str(tmp_path)})
    await ctx.flush()
    fs: LocalFileSystem = ctx.fs
    missing = await fs.resolve(str(tmp_path / "does-not-exist"))
    with pytest.raises(OSError):
        await fs.search_workspace(missing, "anything")


@pytest.mark.asyncio
async def test_entry_cap_bounds_traversal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import magimoire.fs.local as local_module

    monkeypatch.setattr(local_module, "SEARCH_MAX_ENTRIES", 3)
    entries = await _search(root, "src")
    assert len(entries) <= 3


@pytest.mark.asyncio
async def test_missing_directory_query_returns_empty(root: Path) -> None:
    assert await _search(root, "missingdir/file") == []


@pytest.mark.asyncio
async def test_unreadable_subdirectory_is_skipped(root: Path) -> None:
    secret_dir = root / "locked"
    secret_dir.mkdir()
    (secret_dir / "hidden.txt").write_text("x", encoding="utf-8")
    secret_dir.chmod(0o000)
    try:
        entries = await _search(root, "hidden")
    finally:
        secret_dir.chmod(0o755)
    assert all(not e["path"].startswith("locked") for e in entries)


@pytest.mark.asyncio
async def test_dot_fragment_shows_dotfiles(root: Path) -> None:
    entries = await _search(root, ".h")
    paths = [e["path"] for e in entries]
    assert ".hidden" in paths
    assert ".git" not in paths  # excluded even when dotfiles are visible
