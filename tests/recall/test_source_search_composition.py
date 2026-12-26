from __future__ import annotations

import functools
import os
import sqlite3
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import requests
import tiktoken

from synapt.recall import server
from synapt.recall.source_index import (
    SOURCE_INDEX_SUPPORTED,
    DescriptorSourceAdapter,
    IndexedSourceSearchProvider,
    SourceAdmission,
    SourceSearchRequest,
    SourceSearchResult,
    _clear_source_search_providers,
    register_source_search_provider,
    search_registered_sources,
    sync_source,
)


@pytest.fixture(autouse=True)
def _isolated_source_provider_registry():
    _clear_source_search_providers()
    yield
    _clear_source_search_providers()


O200K_MISSING = "tiktoken's o200k_base file is not on this machine and could not be fetched"
# tiktoken fetches the file with no timeout of its own, so the load runs in a
# daemon thread and the run stops waiting for it after this many seconds.
O200K_TIME_LIMIT = 20.0


def _load_o200k(get_encoding, time_limit: float):
    """Return (encoding, error) from one load that cannot hold the run up."""
    outcome: dict = {}

    def load() -> None:
        try:
            outcome["encoding"] = get_encoding("o200k_base")
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=load, daemon=True)
    worker.start()
    worker.join(time_limit)
    if worker.is_alive():
        return None, TimeoutError(f"no answer in {time_limit} seconds")
    return outcome.get("encoding"), outcome.get("error")


def _o200k_or_skip(loaded, ci: bool):
    """Skip a row when the file could not be fetched; in CI that same lack fails.

    Only a failed fetch is a skip. Any other error from tiktoken is raised, so
    the row turns red.
    """
    encoding, error = loaded
    if error is None:
        return encoding
    if not isinstance(error, (requests.RequestException, TimeoutError)):
        raise error
    reason = f"{O200K_MISSING} ({type(error).__name__})"
    if ci:
        pytest.fail(reason)
    pytest.skip(reason)


@functools.cache
def _o200k_load_once():
    return _load_o200k(tiktoken.get_encoding, O200K_TIME_LIMIT)


def _real_o200k():
    """The real o200k_base encoding, asked of tiktoken once per run.

    Called in the row's body, not as a fixture, so a lack in CI reads as a
    failed row rather than an error in setup.
    """
    ci = os.environ.get("CI", "").lower() in ("true", "1")
    return _o200k_or_skip(_o200k_load_once(), ci=ci)


def _gate_outcome(loaded, ci: bool) -> str:
    try:
        _o200k_or_skip(loaded, ci=ci)
    except pytest.skip.Exception:
        return "skipped"
    except pytest.fail.Exception:
        return "failed"
    except ValueError:
        return "raised"
    return "runs"


@pytest.mark.parametrize(
    ("error", "ci", "outcome"),
    [
        (None, False, "runs"),
        (requests.ConnectionError("no route to the host"), False, "skipped"),
        (TimeoutError("no answer"), False, "skipped"),
        (requests.ConnectionError("no route to the host"), True, "failed"),
        (TimeoutError("no answer"), True, "failed"),
        (ValueError("hash mismatch"), False, "raised"),
        (ValueError("hash mismatch"), True, "raised"),
    ],
)
def test_o200k_gate_skips_only_a_failed_fetch_and_never_in_ci(error, ci, outcome) -> None:
    encoding = None if error else object()
    assert _gate_outcome((encoding, error), ci=ci) == outcome


def test_o200k_load_gives_up_at_its_time_limit() -> None:
    release = threading.Event()
    started = time.monotonic()

    encoding, error = _load_o200k(lambda _name: release.wait(), 0.05)

    release.set()
    assert encoding is None
    assert isinstance(error, TimeoutError)
    assert time.monotonic() - started < 5


def test_o200k_load_hands_back_what_tiktoken_gives() -> None:
    sentinel = object()

    assert _load_o200k(lambda _name: sentinel, 5) == (sentinel, None)


def _result() -> SourceSearchResult:
    return SourceSearchResult(
        content="# Decision\n\nScope refraction keeps projection boundaries visible.",
        structural_address="Decision [1]",
        lifecycle="current",
        revision_token="opaque-revision",
        observed_at="2026-09-01T12:00:00+00:00",
    )


def _index(rendered: str):
    return SimpleNamespace(
        sessions={},
        lookup=lambda *args, **kwargs: rendered,
        _last_diagnostics=None,
        _last_conflicts=[],
        _embedding_status="available",
        _embedding_reason="",
    )


def _silence_live_and_freshness(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(
        "synapt.recall.live.search_live_transcript", lambda *args, **kwargs: ""
    )
    monkeypatch.setattr(server, "project_index_dir", lambda: tmp_path / "index")
    monkeypatch.setattr(
        server, "_query_freshness_line", lambda _path: "Freshness: TEST"
    )


def test_registered_source_result_flows_through_ordinary_recall_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _real_o200k()
    requests: list[SourceSearchRequest] = []

    class Provider:
        def search(self, request: SourceSearchRequest):
            requests.append(request)
            return [_result()]

    register_source_search_provider("authorized-source", Provider())
    monkeypatch.setattr(server, "_get_index", lambda: _index("Past session context"))
    _silence_live_and_freshness(monkeypatch, tmp_path)

    rendered = server.recall_search(
        "projection",
        max_chunks=2,
        max_tokens=600,
        after="2026-08-01T00:00:00+00:00",
        before="2026-10-01T00:00:00+00:00",
    )

    assert requests == [
        SourceSearchRequest(
            query="projection",
            limit=2,
            after="2026-08-01T00:00:00+00:00",
            before="2026-10-01T00:00:00+00:00",
        )
    ]
    assert rendered.index("Past session context") < rendered.index(
        "[source:memory_file"
    )
    assert "Scope refraction" in rendered
    assert "opaque-revision" in rendered


@pytest.mark.skipif(
    not SOURCE_INDEX_SUPPORTED,
    reason="descriptor adapter is POSIX-only: os.O_DIRECTORY unavailable",
)
def test_indexed_markdown_flows_through_ordinary_recall_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _real_o200k()
    root = tmp_path / "repository"
    root.mkdir()
    (root / "decision.md").write_text(
        "# Decision\n\nThe amber lattice preserves the deployment boundary.\n",
        encoding="utf-8",
    )
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    admission = SourceAdmission(
        source_id="source-opaque-e2e",
        scope_capability=b"representative-capability",
        root_handle=root_fd,
        root_handle_id="root-handle-e2e",
        admission_epoch=1,
        policy_epoch=1,
        path_disclosure="relative",
    )
    db_path = tmp_path / "source.db"

    def open_store() -> sqlite3.Connection:
        return sqlite3.connect(db_path)

    def authorize(candidate: SourceAdmission) -> bool:
        return candidate.scope_capability == b"representative-capability"

    try:
        receipt = sync_source(
            admission,
            DescriptorSourceAdapter(),
            open_store,
            authorize,
        )
        register_source_search_provider(
            "indexed-repository",
            IndexedSourceSearchProvider(admission, open_store, authorize),
        )
        monkeypatch.setattr(
            server, "_get_index", lambda: _index("Past session context")
        )
        _silence_live_and_freshness(monkeypatch, tmp_path)

        rendered = server.recall_search(
            "amber lattice",
            max_chunks=5,
            max_tokens=600,
        )
        monkeypatch.setattr(server, "_get_index", lambda: _index(""))
        absent_rendered = server.recall_search(
            "violet turbine",
            max_chunks=5,
            max_tokens=600,
        )
    finally:
        os.close(root_fd)

    assert receipt.state == "complete"
    assert receipt.documents_seen == 1
    assert receipt.units_published == 1
    assert rendered.index("Past session context") < rendered.index(
        "[source:memory_file"
    )
    assert "decision.md · Decision [1]" in rendered
    assert "amber lattice preserves the deployment boundary" in rendered.lower()
    assert "No results found." in absent_rendered
    assert "[source:" not in absent_rendered
    assert "amber lattice" not in absent_rendered.lower()


def test_registered_source_can_answer_when_transcript_index_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _real_o200k()
    class Provider:
        def search(self, request: SourceSearchRequest):
            return [_result()]

    register_source_search_provider("authorized-source", Provider())
    monkeypatch.setattr(server, "_get_index", lambda: None)
    _silence_live_and_freshness(monkeypatch, tmp_path)

    rendered = server.recall_search("projection")

    assert "Scope refraction" in rendered
    assert "Run `synapt recall setup`" not in rendered


def test_source_provider_failure_does_not_discard_existing_recall_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    class FailingProvider:
        def search(self, request: SourceSearchRequest):
            raise RuntimeError("private provider detail must not escape")

    register_source_search_provider("failing-source", FailingProvider())
    monkeypatch.setattr(server, "_get_index", lambda: _index("Past session context"))
    _silence_live_and_freshness(monkeypatch, tmp_path)

    rendered = server.recall_search("projection")

    assert "Past session context" in rendered
    assert "private provider detail" not in rendered


def test_compositor_enforces_lifecycle_and_date_window_when_provider_does_not() -> None:
    current = _result()
    stale = SourceSearchResult(
        content="stale source content",
        structural_address="Decision [2]",
        lifecycle="stale",
        revision_token="stale-revision",
        observed_at="2026-09-01T12:00:00+00:00",
    )
    too_old = SourceSearchResult(
        content="out of window content",
        structural_address="Decision [3]",
        lifecycle="current",
        revision_token="old-revision",
        observed_at="2026-07-01T12:00:00+00:00",
    )

    class Provider:
        def search(self, request: SourceSearchRequest):
            return [stale, too_old, current]

    register_source_search_provider("unfiltered-source", Provider())

    results = search_registered_sources(
        SourceSearchRequest(
            query="projection",
            limit=5,
            after="2026-08-01T00:00:00+00:00",
            before="2026-10-01T00:00:00+00:00",
        )
    )

    assert results == [current]


def _found(observed_at: str, **window) -> bool:
    """Whether a source result of that time is found inside the caller's date window."""
    result = replace(_result(), observed_at=observed_at)

    class Provider:
        def search(self, request: SourceSearchRequest):
            return [result]

    _clear_source_search_providers()
    register_source_search_provider("dated-source", Provider())
    return search_registered_sources(
        SourceSearchRequest(query="projection", limit=5, **window)
    ) == [result]


@pytest.mark.parametrize(
    "window",
    [
        {"after": "2026-08-01"},
        {"before": "2026-10-01"},
        {"after": "2026-08-01T00:00:00"},
        {"after": "", "before": ""},
        {"after": "", "before": "2026-10-01"},
        {"after": "2026-08-01", "before": ""},
    ],
)
def test_a_date_without_a_zone_keeps_the_source_results_inside_it(window) -> None:
    assert _found("2026-09-01T12:00:00+00:00", **window)


@pytest.fixture(params=["UTC", "America/Chicago", "Asia/Tokyo"])
def machine_zone(request, monkeypatch: pytest.MonkeyPatch):
    if not hasattr(time, "tzset"):
        pytest.skip("this platform cannot change the zone of a running process")
    with monkeypatch.context() as patch:
        patch.setenv("TZ", request.param)
        time.tzset()
        yield request.param
    time.tzset()


def test_a_date_without_a_zone_starts_at_midnight_utc(machine_zone) -> None:
    midnight = "2026-08-01T00:00:00+00:00"
    assert _found("2026-09-01T12:00:00+00:00", after="2026-08-01")
    assert _found(midnight, after="2026-08-01")
    assert not _found(midnight, before="2026-08-01")
    assert not _found("2026-07-31T23:59:59+00:00", after="2026-08-01")


def test_a_date_with_a_zone_keeps_its_zone() -> None:
    assert not _found("2026-08-01T05:59:00+00:00", after="2026-08-01T00:00:00-06:00")
    assert _found("2026-08-01T06:00:00+00:00", after="2026-08-01T00:00:00-06:00")


@pytest.mark.parametrize(
    ("observed_at", "window"),
    [
        ("2026-09-01T12:00:00+00:00", {"after": "soon"}),
        ("2026-09-01T12:00:00+00:00", {"before": "soon"}),
        ("2026-09-01T12:00:00", {"after": "2026-08-01"}),
        ("2026-09-01T12:00:00", {"before": "2026-10-01"}),
    ],
)
def test_a_date_or_a_result_time_that_cannot_be_placed_is_left_out(
    observed_at: str, window
) -> None:
    assert not _found(observed_at, **window)


def test_recall_search_shows_a_source_result_for_a_date_without_a_zone(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    class Provider:
        def search(self, request: SourceSearchRequest):
            return [_result()]

    register_source_search_provider("authorized-source", Provider())
    monkeypatch.setattr(server, "_get_index", lambda: _index("Past session context"))
    # The cut to a token budget needs an encoding file that may have to be downloaded; this test is about dates.
    monkeypatch.setattr(server, "_truncate_source_to_tokens", lambda text, _budget: text)
    _silence_live_and_freshness(monkeypatch, tmp_path)

    rendered = server.recall_search("projection", after="2026-08-01")

    assert "Scope refraction" in rendered


def test_explicit_historical_mode_can_return_stale_source_result() -> None:
    stale = SourceSearchResult(
        content="stale source content",
        structural_address="Decision [2]",
        lifecycle="stale",
        revision_token="stale-revision",
        observed_at="2026-09-01T12:00:00+00:00",
    )

    class Provider:
        def search(self, request: SourceSearchRequest):
            return [stale]

    register_source_search_provider("historical-source", Provider())

    results = search_registered_sources(
        SourceSearchRequest(
            query="projection",
            limit=5,
            include_historical=True,
        )
    )

    assert results == [stale]


def test_zero_token_search_never_invokes_registered_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    calls: list[SourceSearchRequest] = []

    class Provider:
        def search(self, request: SourceSearchRequest):
            calls.append(request)
            return [_result()]

    register_source_search_provider("must-not-run", Provider())
    monkeypatch.setattr(server, "_get_index", lambda: _index(""))
    _silence_live_and_freshness(monkeypatch, tmp_path)

    server.recall_search("projection", max_tokens=0)

    assert calls == []


def test_source_render_respects_its_real_token_share(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The wake-path source share is a real o200k token ceiling, not chars/4."""
    o200k_base = _real_o200k()
    punctuation_heavy = "[]{}()<>:;|/\\\\" * 260

    class Provider:
        def search(self, request: SourceSearchRequest):
            return [
                SourceSearchResult(
                    content=punctuation_heavy,
                    structural_address="Budget [1]",
                    lifecycle="current",
                    revision_token="r",
                    observed_at="2026-09-16T00:00:00+00:00",
                )
            ]

    register_source_search_provider("real-token-budget", Provider())
    monkeypatch.setattr(server, "_get_index", lambda: None)
    _silence_live_and_freshness(monkeypatch, tmp_path)
    monkeypatch.setattr(server, "_query_freshness_line", lambda _path: "\nFooter token token token")

    source_renders: list[str] = []
    original_truncate = server._truncate_source_to_tokens

    def capture_source_render(text: str, max_tokens: int) -> str:
        truncated = original_truncate(text, max_tokens)
        source_renders.append(truncated)
        return truncated

    monkeypatch.setattr(server, "_truncate_source_to_tokens", capture_source_render)

    rendered = server.recall_search("budget", max_tokens=1500)

    assert len(source_renders) == 1
    assert len(o200k_base.encode(source_renders[0])) <= 500
    assert len(o200k_base.encode(rendered)) > 500
