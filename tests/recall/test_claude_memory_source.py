"""R3 "Memory Everywhere" first fruit: admit and index an agent's own
Claude Code memory directory as a recall source, and answer a query
through it without bulk-loading the files into knowledge nodes.

TDD: these tests fail until claude_memory_source.py ships.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from synapt.recall.core import _gripspace_cache, project_data_dir
from synapt.recall.source_index import (
    SOURCE_INDEX_SUPPORTED,
    SourceSearchRequest,
    _clear_source_search_providers,
    search_registered_sources,
)

pytestmark = pytest.mark.skipif(
    not SOURCE_INDEX_SUPPORTED,
    reason="descriptor adapter is POSIX-only: os.O_DIRECTORY unavailable",
)


def _make_gripspace(root: Path, name: str = "gripspace") -> Path:
    grip = root / name
    (grip / ".gitgrip").mkdir(parents=True)
    (grip / ".gitgrip" / "griptrees.json").write_text('{"griptrees": {}}')
    return grip


def _write_memory_files(home: Path, gripspace_root: Path) -> Path:
    """Lay down a MEMORY.md plus one linked topic file at the exact path
    Claude Code itself would use for this gripspace root, under a fake
    ``home``. No markdown-link-following code is exercised or needed:
    DescriptorSourceAdapter already walks every .md file under the
    admitted root."""
    from synapt.recall.core import project_slug

    slug = project_slug(gripspace_root)
    memory_dir = home / ".claude" / "projects" / slug / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "MEMORY.md").write_text(
        "# MEMORY\n\n- [Vorn-mat lane](vorn_mat_lane.md) — publication boundary notes\n",
        encoding="utf-8",
    )
    # The query phrase deliberately does not end the unit's content: a
    # measured source_index tokenizer quirk (tokenchars + porter glue
    # trailing punctuation onto the LAST token of a unit's content, so a
    # bare query for that literal final word silently fails to match --
    # filed separately, out of scope for this fix) means a fixture whose
    # matching phrase is content-final gives a false negative unrelated to
    # anything this module does.
    (memory_dir / "vorn_mat_lane.md").write_text(
        "---\nname: vorn-mat-lane\n---\n\n"
        "Phase 3 active-eviction work stays private until Layne reratifies "
        "scope, see the tracker for the current status.\n",
        encoding="utf-8",
    )
    return memory_dir


@pytest.fixture(autouse=True)
def _isolated_registry_and_cache():
    _clear_source_search_providers()
    _gripspace_cache.clear()
    yield
    _clear_source_search_providers()
    _gripspace_cache.clear()


class TestAdmitAndIndexClaudeMemory:
    def test_no_gripspace_returns_none_without_error(self, tmp_path, monkeypatch):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        outside = tmp_path / "not-a-gripspace"
        outside.mkdir()
        monkeypatch.chdir(outside)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)

        assert admit_and_index_claude_memory() is None

    def test_gripspace_with_no_memory_dir_returns_none_without_error(
        self, tmp_path, monkeypatch
    ):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        monkeypatch.chdir(grip)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty-home")

        assert admit_and_index_claude_memory() is None

    def test_indexes_memory_dir_and_answers_query_through_registered_search(
        self, tmp_path, monkeypatch
    ):
        """The thinnest slice: one admitted directory (MEMORY.md + one linked
        topic file), synced, registered, and found through the SAME bridge
        recall_search already composes over (search_registered_sources) --
        not the low-level search_source, since that composition is the part
        with zero real production callers today."""
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        home = tmp_path / "home"
        _write_memory_files(home, grip)
        monkeypatch.chdir(grip)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: home)

        receipt = admit_and_index_claude_memory()
        assert receipt is not None
        assert receipt.state == "complete"
        assert receipt.documents_seen == 2

        results = search_registered_sources(
            SourceSearchRequest(query="active-eviction reratifies scope", limit=5)
        )
        assert len(results) == 1
        result = results[0]
        assert result.source_kind == "claude_memory"
        assert result.relative_path == "vorn_mat_lane.md"
        assert "reratifies" in result.content

    def test_the_index_goes_in_the_store_of_the_root_named_not_one_further_up(self, tmp_path, monkeypatch):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        outer = _make_gripspace(tmp_path)
        named = outer / "drafts"
        named.mkdir()
        home = tmp_path / "home"
        _write_memory_files(home, named)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("SYNAPT_RECALL_ROOT", raising=False)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: home)
        assert project_data_dir(named) == project_data_dir(outer)  # control: a second look at the root goes up
        monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(named))

        receipt = admit_and_index_claude_memory()

        assert receipt is not None and receipt.documents_seen == 2
        assert (named / ".synapt" / "recall" / "source_index" / "claude_memory.db").is_file()
        assert not (outer / ".synapt").exists()

    def test_indexes_a_memory_dir_that_exists_only_under_the_configured_root(
        self, tmp_path, monkeypatch
    ):
        """Claude Code with $CLAUDE_CONFIG_DIR writes memory there, not under ~/.claude."""
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        config = tmp_path / "accounts" / "core"
        written = _write_memory_files(tmp_path / "staging", grip)
        target = config / "projects" / written.parent.name / "memory"
        target.parent.mkdir(parents=True)
        written.rename(target)
        monkeypatch.chdir(grip)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))

        receipt = admit_and_index_claude_memory()

        assert receipt is not None and receipt.state == "complete"
        assert receipt.documents_seen == 2

    def test_memory_only_under_home_claude_is_found_when_a_config_dir_is_set(
        self, tmp_path, monkeypatch
    ):
        """Memory written before CLAUDE_CONFIG_DIR was set stays under ~/.claude; it is still found."""
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        home = tmp_path / "home"
        _write_memory_files(home, grip)
        (tmp_path / "accounts" / "core" / "projects").mkdir(parents=True)
        monkeypatch.chdir(grip)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: home)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "accounts" / "core"))

        receipt = admit_and_index_claude_memory()

        assert receipt is not None and receipt.documents_seen == 2

    def test_indexes_memory_under_a_relative_config_dir_resolved_against_the_gripspace(
        self, tmp_path, monkeypatch
    ):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        written = _write_memory_files(tmp_path / "staging", grip)
        target = grip.resolve() / "relcfg" / "projects" / written.parent.name / "memory"
        target.parent.mkdir(parents=True)
        written.rename(target)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip))
        monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", "relcfg")

        receipt = admit_and_index_claude_memory()

        assert receipt is not None and receipt.documents_seen == 2

    def test_cwd_outside_gripspace_with_gripspace_root_env_finds_same_file(
        self, tmp_path, monkeypatch
    ):
        """The CWD-independence claim: a caller whose process cwd is nowhere
        near the gripspace, with only GRIPSPACE_ROOT pointing back at it,
        must resolve and index the identical memory directory -- this is the
        exact shape that bit the channel store before today's fix."""
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        home = tmp_path / "home"
        _write_memory_files(home, grip)
        scratchpad = tmp_path / "scratchpad"
        scratchpad.mkdir()
        monkeypatch.chdir(scratchpad)
        monkeypatch.setenv("GRIPSPACE_ROOT", str(grip))
        monkeypatch.setattr(Path, "home", lambda: home)

        receipt = admit_and_index_claude_memory()
        assert receipt is not None
        assert receipt.state == "complete"
        assert receipt.documents_seen == 2

        results = search_registered_sources(
            SourceSearchRequest(query="active-eviction reratifies scope", limit=5)
        )
        assert len(results) == 1
        assert results[0].relative_path == "vorn_mat_lane.md"

        # And the store landed under the GRIPSPACE_ROOT coordinate, not the
        # scratchpad cwd -- same guarantee project_data_dir already gives
        # every other recall store.
        db_path = project_data_dir(grip) / "source_index" / "claude_memory.db"
        assert db_path.exists()

    def test_second_call_reuses_unchanged_documents(self, tmp_path, monkeypatch):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        grip = _make_gripspace(tmp_path)
        home = tmp_path / "home"
        _write_memory_files(home, grip)
        monkeypatch.chdir(grip)
        monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
        monkeypatch.setattr(Path, "home", lambda: home)

        first = admit_and_index_claude_memory()
        second = admit_and_index_claude_memory()
        assert first.state == "complete"
        assert second.state == "complete"
        assert second.documents_reused == 2


class TestSecondAdmissionInSameProcessStaysSearchable:
    """register_source_search_provider() keyed the process-wide
    registry on the fixed constant CLAUDE_MEMORY_SOURCE_ID, so a second
    admit_and_index_claude_memory() call for a DIFFERENT gripspace root in
    the same process collided with the registry's overwrite guard and was
    silently swallowed -- the second root's content synced correctly to
    its own on-disk store but was never reachable through
    search_registered_sources(), the bridge recall's own search path
    composes over. Two distinct roots, admitted in one process, must both
    answer a query for their own content -- a second source genuinely
    coexisting with the first, not a hypothetical."""

    def test_two_distinct_gripspace_roots_are_both_searchable(
        self, tmp_path, monkeypatch
    ):
        from synapt.recall.claude_memory_source import admit_and_index_claude_memory

        home = tmp_path / "home"

        grip_a = _make_gripspace(tmp_path, name="gripspace-a")
        _write_memory_files(home, grip_a)
        # _write_memory_files always writes the same fixed filename/content;
        # give root B its own distinguishable topic file+phrase so the two
        # roots' content can't be confused for one another by coincidence.
        from synapt.recall.core import project_slug

        grip_b = _make_gripspace(tmp_path, name="gripspace-b")
        memory_dir_b = home / ".claude" / "projects" / project_slug(grip_b) / "memory"
        memory_dir_b.mkdir(parents=True)
        (memory_dir_b / "MEMORY.md").write_text(
            "# MEMORY\n\n- [Second root lane](second_root_lane.md)\n",
            encoding="utf-8",
        )
        (memory_dir_b / "second_root_lane.md").write_text(
            "Second root private content marker zeltrafoxgamma present here too.\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(Path, "home", lambda: home)

        receipt_a = admit_and_index_claude_memory(project_dir=grip_a)
        assert receipt_a is not None and receipt_a.state == "complete"

        receipt_b = admit_and_index_claude_memory(project_dir=grip_b)
        assert receipt_b is not None and receipt_b.state == "complete"

        results_a = search_registered_sources(
            SourceSearchRequest(query="active-eviction reratifies scope", limit=5)
        )
        assert len(results_a) == 1, (
            "root A's content must still be searchable after a second "
            "root is admitted in the same process"
        )

        results_b = search_registered_sources(
            SourceSearchRequest(query="zeltrafoxgamma", limit=5)
        )
        assert len(results_b) == 1, (
            "root B synced successfully (receipt.state == 'complete') but "
            "its content is unreachable through search_registered_sources "
            "-- the second admission silently lost its registry slot"
        )
        assert results_b[0].relative_path == "second_root_lane.md"


class TestSyncClaudeMemorySourceOnStartup:
    """server._sync_claude_memory_source_on_startup(): the eager-at-startup
    wiring point, exercised in isolation from a real FastMCP instance and
    a real memory directory (register_tools() itself must NOT trigger this
    -- several tests call register_tools() directly against whatever
    memory directory happens to exist on the machine running the suite)."""

    @pytest.fixture(autouse=True)
    def _no_stop(self, monkeypatch):
        # The rows below look at the receipt's line; the rows under a no-auto-capture are in test_no_capture_roads.py.
        from synapt.recall import server

        monkeypatch.setattr(server, "capture_stop", lambda: None)

    def test_no_receipt_logs_nothing(self, monkeypatch, capsys):
        from synapt.recall import server

        monkeypatch.setattr(
            "synapt.recall.claude_memory_source.admit_and_index_claude_memory",
            lambda: None,
        )
        server._sync_claude_memory_source_on_startup()
        assert capsys.readouterr().err == ""

    def test_receipt_logs_one_line_naming_state_files_and_generation(
        self, monkeypatch, capsys
    ):
        from synapt.recall import server
        from synapt.recall.source_index import SourceScanReceipt

        monkeypatch.setattr(
            "synapt.recall.claude_memory_source.admit_and_index_claude_memory",
            lambda: SourceScanReceipt(
                scan_id="scan_test", state="complete", generation=1,
                documents_seen=2, units_published=2, documents_reused=0,
            ),
        )
        server._sync_claude_memory_source_on_startup()
        err = capsys.readouterr().err
        assert "[claude_memory]" in err
        assert "complete" in err
        assert "2 file(s)" in err
        assert "generation 1" in err

    def test_parser_limit_receipt_log_names_attempted_units_and_knob(
        self, monkeypatch, capsys
    ):
        from synapt.recall import server
        from synapt.recall.source_index import SourceScanReceipt

        monkeypatch.setattr(
            "synapt.recall.claude_memory_source.admit_and_index_claude_memory",
            lambda: SourceScanReceipt(
                scan_id="scan_test",
                state="parser_limit_exceeded",
                documents_seen=691,
                units_attempted=1_730,
                parser_units=1_000,
            ),
        )
        server._sync_claude_memory_source_on_startup()
        err = capsys.readouterr().err
        assert "parser_limit_exceeded" in err
        assert "1730 units attempted vs parser_units=1000" in err

    def test_admission_exception_never_raises_or_blocks_startup(
        self, monkeypatch, capsys
    ):
        from synapt.recall import server

        def _boom():
            raise RuntimeError("disk exploded")

        monkeypatch.setattr(
            "synapt.recall.claude_memory_source.admit_and_index_claude_memory", _boom
        )
        server._sync_claude_memory_source_on_startup()  # must not raise
        assert capsys.readouterr().err == ""

    def test_register_tools_alone_does_not_trigger_a_real_memory_scan(
        self, monkeypatch
    ):
        """The regression this class exists to prevent: register_tools()
        is called directly by several other test files against a real
        FastMCP instance, and must never reach a real filesystem scan."""
        import synapt.recall.server as server

        called = []
        monkeypatch.setattr(
            "synapt.recall.claude_memory_source.admit_and_index_claude_memory",
            lambda: called.append(True),
        )

        class _FakeMCP:
            def tool(self):
                return lambda fn: fn

        server.register_tools(_FakeMCP())
        assert called == []


def _write_coordinator_scale_memory(home: Path, gripspace_root: Path) -> int:
    """Lay down a memory directory that parses into the measured 1,730 units.

    Same location contract as ``_write_memory_files`` (the path Claude Code
    itself would use for this gripspace root, under a fake home). The unit
    count is DERIVED from the real parser so fixture drift cannot pass
    silently.
    """
    from synapt.recall.core import project_slug
    from synapt.recall.source_index import parse_markdown

    memory_dir = home / ".claude" / "projects" / project_slug(gripspace_root) / "memory"
    memory_dir.mkdir(parents=True)
    total = 0
    for i in range(173):  # x 10 headings = the measured aggregate
        body = "".join(
            f"# Section {i}.{j}\n\nBody text for unit {i}.{j}.\n\n" for j in range(1, 11)
        )
        (memory_dir / f"mem-{i:03d}.md").write_text(body, encoding="utf-8")
        total += len(parse_markdown(body.encode("utf-8")))
    return total


def test_production_caller_admits_a_coordinator_scale_memory_dir(
    tmp_path, monkeypatch
):
    """recall#1197 through the USER's path, not the API's.

    ``admit_and_index_claude_memory`` is the only production caller of
    ``sync_source`` and it passes no ``limits`` -- so this asserts the exact
    thing a coordinator meets at startup: their own memory directory, at the
    measured size, admitted with no configuration and no override.
    """
    from synapt.recall.claude_memory_source import admit_and_index_claude_memory

    grip = _make_gripspace(tmp_path)
    home = tmp_path / "home"
    units = _write_coordinator_scale_memory(home, grip)
    assert units == 1_730, f"fixture drift: parser reports {units} units"

    monkeypatch.chdir(grip)
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.setattr(Path, "home", lambda: home)

    receipt = admit_and_index_claude_memory()
    assert receipt is not None
    assert receipt.state == "complete", (
        f"the production caller's default refused a real coordinator-scale "
        f"memory dir: state={receipt.state!r} "
        f"units_attempted={receipt.units_attempted} "
        f"parser_units={receipt.parser_units}"
    )
    assert receipt.units_published == 1_730
