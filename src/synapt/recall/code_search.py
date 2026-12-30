"""recall_code: composes the code symbol index (code_index.py) with ordinary
recall_search to answer natural-language questions about this repo's code and
what the team has said about it. No new index, no new store -- read-only
composition over two existing OSS primitives, plus an optional per-hit
annotation discovered through the same entry-point seam shape already used
by ``synapt.backends`` (see ``_model_router.py``).

Design history (2026-09-02, exploratory-then-hardened): the naive tokenizer
first tried fed literal English filler words to find_symbols, which ranks
exact > prefix > SUBSTRING (code_index.py). "catch" from a natural-language
question substring-matched unrelated cmd_catchup-family symbols and crowded
out the actually-named symbol within a fixed result budget. A stopword
filter and a global rank-then-truncate sort (collect every candidate across
every token first, THEN sort by match kind, THEN truncate) close that gap
structurally: a token whose own substring noise alone reaches max_symbols
can no longer crowd out a later token's exact hit by arrival order, which a
stopword blocklist alone cannot guarantee (it is necessarily incomplete).

No intent classifier: recall_code stays best-effort and surfaces HOW each
hit matched (exact/prefix/substring) and which query token produced it, so
the caller judges relevance itself -- a question with no real symbol in it
(e.g. "why is config push-and-resolve to main with no PR") still returns
code hits, but every one reads as substring/prefix noise on a generic word
rather than a confident false positive."""

from __future__ import annotations

import importlib.metadata
import logging
import re
from pathlib import Path
from typing import Callable

from synapt._models._utils import error_trace
from synapt.recall.code_index import find_symbols
from synapt.recall import server as recall_server

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    """
    a an the is are was were be been being do does did doesn doesnt don dont
    why how what when where who which but and or not no yes if then than
    this that these those it its of to in on at by for with without from
    as into onto up down out over under again further once here there all
    any both each few more most other some such only own same so too very
    can will just should now catch catches caught
    """.split()
)

_MATCH_KIND_RANK = {"exact": 0, "prefix": 1, "substring": 2}

# How many candidates each token contributes before the global sort -- must
# exceed max_symbols, or a token with enough of its own noise (e.g. "config"
# alone can return several substring hits) still crowds out a later token's
# exact hit within its own per-token slice before the global sort ever sees
# it.
_CANDIDATE_POOL_PER_TOKEN = 100
# 20 was measured too small on the first real query through the MCP tool
# (2026-09-06): "build" alone substring-matches well over 20 symbols in this
# repo, so ``_acquire_build_lock`` never entered the pool for either of the
# two words it contains and coverage ranking had nothing to rank. 100 costs
# one indexed SQLite query per token and is still bounded.


def _stem(word: str, *, bare_e: bool = False) -> str:
    """Fold the plainest English inflections so a question's "acquired" can
    meet a symbol's "acquire" and "indexes" can meet "index". Deliberately
    tiny: strip one of ed / es / s / ing when at least four letters remain.
    Not a stemmer; a coverage aid that never widens below four characters.

    ``bare_e=True`` also strips a lone trailing "e" (checked last, lowest
    priority), closing an asymmetry measured 2026-09-11 on a real query
    against this repo's own code: "merges"/"merged"/"merging" already
    stemmed to "merg" under the other four rules, but bare "merge" stemmed
    to itself, since a lone trailing "e" matched none of them. That left a
    symbol's own present-tense name unable to meet the query's inflected
    form of the same word (merge vs merged, score vs scored, tokenize vs
    tokenized) while every OTHER inflection of the same word already
    converged -- an inconsistency in ``name_match_ratio``'s WORD-LEVEL
    equality comparison, not a new capability.

    Default False, and callers feeding ``token_coverage``'s SUBSTRING
    check (find_symbols' own tokens, and the coverage word list in
    ``recall_code``) must stay at the default: measured the same day,
    turning "state" into "stat" made it a substring of the unrelated
    symbol "stats" ("where is session state saved" ranked stats/stats/
    stats/stats ahead of every real session_* symbol) -- a false
    substring collision that widening the STEM never causes for a
    word-level equality check, only for a substring-containment one. Only
    ``_name_match_ratio`` (and the query-word set built for it) opts in."""
    suffixes = ("ing", "ed", "es", "s", "e") if bare_e else ("ing", "ed", "es", "s")
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word

# --- Optional per-hit annotator seam ---
# A downstream layer may register a per-hit annotation callable via the
# 'synapt.annotators' entry point group -- same discovery shape as
# 'synapt.backends' in _model_router.py: loaded once, cached, and a missing
# or failing entry point degrades to no annotation rather than an error.
# Signature: annotator(repo_root, path, line_start, line_end) -> list[dict]

_ANNOTATOR_GROUP = "synapt.annotators"
_annotator_loaded: bool = False
_annotator: Callable[[str, str, int, int], list[dict]] | None = None


def _load_annotator() -> Callable[[str, str, int, int], list[dict]] | None:
    """Discover the optional per-hit annotator via the synapt.annotators
    entry-point group. Loaded once and cached for the process; an absent
    group, or an entry point that fails to load, leaves annotation off."""
    global _annotator_loaded, _annotator
    if _annotator_loaded:
        return _annotator
    _annotator_loaded = True
    for ep in importlib.metadata.entry_points(group=_ANNOTATOR_GROUP):
        try:
            _annotator = ep.load()
            logger.debug("Loaded annotator entry point: %s", ep.name)
            break
        except Exception as exc:
            logger.debug(
                "Annotator entry point %r failed to load: %s", ep.name, error_trace(exc)
            )
    return _annotator


def _identifier_tokens(query: str) -> list[str]:
    """Split a natural-language query into candidate symbol-name tokens.

    A phrase like "cold no-caller refresh" contains no literal symbol name
    (the real function might be cold_no_caller_refresh), so this also tries
    the whole query joined on underscores and on nothing, in addition to raw
    tokens -- the thinnest thing that could plausibly match without a real
    tokenizer or fuzzy matcher. English filler words are dropped so they
    don't crowd out real symbol names in the fixed-size result budget."""
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
    raw = [t for t in raw if t.lower() not in _STOPWORDS]
    raw = list(dict.fromkeys(raw + [_stem(t.lower()) for t in raw]))
    joined_underscore = "_".join(re.findall(r"[A-Za-z]+", query))
    joined_none = "".join(re.findall(r"[A-Za-z]+", query)).lower()
    candidates = list(dict.fromkeys(raw + [joined_underscore, joined_none, query]))
    return [c for c in candidates if len(c) >= 3]


# Directory basenames that conventionally hold vendored, reference, or
# third-party code rather than the project's own production sources --
# industry-standard names (vendor/, node_modules/, third_party/) plus this
# gripspace's own read-only comparison and research conventions
# (reference/, research/, documented in the gripspace's own CLAUDE.md).
# Matched against ANY path component so a nested checkout (reference/
# hindsight/...) is caught, not only a first-level one.
#
# Known tradeoff, accepted: this also demotes a PRODUCTION path that merely
# happens to have a directory component of the same name (a docs/reference/
# tree inside someone's own project, say). Acceptable for symbol ranking --
# a rare false demotion inside home code is a much smaller cost than the
# common case this exists for (a real vendored/reference sibling routinely
# outranking home code), and the caller still SEES the hit, just later.
_FOREIGN_DIR_NAMES = frozenset(
    {
        "reference",
        "research",
        "vendor",
        "vendored",
        "third_party",
        "thirdparty",
        "node_modules",
    }
)


def _git_top(path) -> "Path | None":
    """Walk up from ``path`` to the nearest ancestor containing ``.git``, or
    None if no ancestor has one. Bounded so a bad path can't spin forever."""
    current = Path(path).resolve()
    for _ in range(64):
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent
    return None


def _has_foreign_component(rel_path: str) -> bool:
    """A named-convention check that works regardless of ``repo_root``'s own
    git identity: any directory component matching a known vendored/
    reference/research name flags the whole path foreign."""
    parts = rel_path.replace("\\", "/").split("/")[:-1]
    return any(p.lower() in _FOREIGN_DIR_NAMES for p in parts)


def _is_foreign_path(repo_root, rel_path: str, home_git_top, cache: dict) -> bool:
    """A hit is foreign when EITHER (a) its path carries a known vendored/
    reference/research directory component -- the signal that actually
    fires when ``repo_root`` is an ungoverned directory sitting above
    several sibling projects, which is the shape behind most of a
    nine-question replay's wrong answers -- or (b) it lives inside a DIFFERENT
    git repository than the one ``repo_root`` itself belongs to, catching a
    genuine vendored submodule embedded within an otherwise well-scoped
    project. When ``repo_root`` has no git identity of its own, (b)
    degenerates to no signal (every candidate would look equally foreign);
    (a) is what carries the fixture's actual measured improvement."""
    if _has_foreign_component(rel_path):
        return True
    if home_git_top is None:
        return False
    hit_dir = (Path(repo_root) / rel_path).parent
    if hit_dir in cache:
        return cache[hit_dir]
    result = _git_top(hit_dir) != home_git_top
    cache[hit_dir] = result
    return result


_KIND_RANK = {"class": 0, "function": 0, "method": 0}
# A class/function/method is a definition the reader can read as an answer;
# a bare constant rarely is. Unknown/unseen kinds default to 1 (with the
# constants) rather than 0, so an unrecognized future kind doesn't silently
# claim the definition-preference tier it hasn't earned.


def _name_words(name: str) -> list[str]:
    """Split a symbol name into lowercase word parts across snake_case and
    camelCase boundaries, so ``ChannelMessage`` yields ["channel",
    "message"] and ``recall_channel`` yields ["recall", "channel"] --
    the same granularity _identifier_tokens already uses on the query
    side, applied here to the SYMBOL side so the two can be compared."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    parts = re.split(r"[_\W]+", spaced)
    return [p.lower() for p in parts if p]


def _name_match_ratio(name: str, query_words: set) -> float:
    """How much of the SYMBOL's own name is explained by the query, not how
    much of the query the symbol happens to contain. ``channel_post``
    against a query covering "channel"+"post" scores 1.0 (the whole name is
    query content); ``test_recall_channel_uses_registry_dispatch`` against
    the same two covered words scores ~0.29 (2 of 7) even though its RAW
    token_coverage is the same. This is what lets a short, precise
    production symbol outrank a long incidental match without touching
    token_coverage's own well-justified role as the primary signal (design
    history above: "coverage ranks first")."""
    words = [_stem(w, bare_e=True) for w in _name_words(name) if w not in _STOPWORDS]
    if not words:
        return 0.0
    covered = sum(1 for w in words if w in query_words)
    return covered / len(words)


def _path_match_ratio(path: str, query_words: set) -> float:
    """Measure how much of the query names a hit's module path.

    This is intentionally a path-class signal, not a fuzzy retrieval score:
    it splits path components and the module basename into the same word form
    used for symbol names. A question naming ``storage`` can therefore prefer
    ``storage.py`` over a peer whose symbol happens to contain only the broad
    scope word ``recall``.
    """
    if not query_words:
        return 0.0
    words = {
        _stem(word, bare_e=True)
        for word in _name_words(path.replace("/", "_"))
        if word not in _STOPWORDS
    }
    return sum(1 for word in query_words if word in words) / len(query_words)


def _is_test_path(path: str) -> bool:
    """A test file is a legitimate hit but never the definition a reader is
    looking for first; it ranks before foreign paths only, ahead of raw
    coverage -- promoted from a coverage tie-break to an absolute
    production-before-test preference alongside path affinity above, so a
    test symbol matching an extra incidental word (e.g. the repo's own name
    in a fixture's docstring) no longer outranks a production symbol."""
    parts = path.replace("\\", "/").split("/")
    base = parts[-1]
    return (
        any(part in ("test", "tests") for part in parts[:-1])
        or base.startswith("test_")
        or base.endswith(("_test.py", ".test.ts", ".test.js", "_test.go", "_test.rs"))
    )


def _match_kind(symbol_name: str, token: str) -> str:
    """Mirror find_symbols' own rank (code_index.py) so the caller can see
    it, without touching the shared primitive: exact, prefix, or substring.
    find_symbols' WHERE clause guarantees every returned row contains
    `token` as a case-insensitive substring of `symbol_name`, so there is no
    fourth case -- these three are exhaustive over what it can return."""
    if symbol_name == token:
        return "exact"
    if symbol_name.lower().startswith(token.lower()):
        return "prefix"
    return "substring"


def hit_sort_key(h: dict) -> tuple:
    """The order a recall_code answer ranks symbol hits in. Exposed so an answer
    merged from several repos ranks exactly as one repo's does."""
    return (
        h["is_foreign"],
        h["is_test"],
        -h["path_match_ratio"],
        -h["token_coverage"],
        -h["name_match_ratio"],
        _MATCH_KIND_RANK[h["match_kind"]],
        _KIND_RANK.get(h.get("kind"), 1),
        h["name"],
    )


def merged_hit_sort_key(h: dict) -> tuple:
    """The order for an answer merged from SEVERAL repos: a symbol covering more
    of the question's words outranks one whose path shares a single word.

    Within one repo a path match is a useful tiebreak; across many repos nearly
    every member has files whose path shares a word with a plain-English
    question, so that signal is noise and buries the symbol the question names.
    Everything else is ``hit_sort_key``'s order.
    """
    return (
        h["is_foreign"],
        h["is_test"],
        -h["token_coverage"],
        -h["path_match_ratio"],
        -h["name_match_ratio"],
        _MATCH_KIND_RANK[h["match_kind"]],
        _KIND_RANK.get(h.get("kind"), 1),
        h["name"],
    )


def recall_code(
    query: str,
    *,
    db_path: str,
    repo: str,
    repo_root: str,
    max_symbols: int = 5,
    max_chunks: int = 3,
    memories: bool = True,
    sort_key=None,
) -> dict:
    """Answer a natural-language question about this repo's code plus what
    the team has said about it. Composes find_symbols (code index) with
    recall_search (transcript/channel/journal memory) and, through the
    optional synapt.annotators seam, a per-hit annotation.

    ``db_path``/``repo`` select the code index to query (see
    ``code_index.index_repo``); ``repo_root`` is the working tree an
    annotator would read from. No caller-global state -- every input is
    explicit so a caller (CLI, MCP tool, dashboard) can point this at any
    indexed repo.

    Returns:
        {
            "query": str,
            "symbols": [{name, kind, path, line_start, line_end, signature,
                         matched_token, match_kind, token_coverage,
                         path_match_ratio, is_test,
                         annotation?, annotation_error?}],
            "has_code_hit": bool,
            "has_memory_hit": bool,
            "memories": str,
        }

    ``annotation`` is present only when an annotator is registered and
    succeeds; its absence (no annotator registered) is silent -- no error,
    no "annotation_error" key. An annotator import/call failure sets
    "annotation_error" instead of raising, since annotation is enrichment,
    not the answer.
    """
    # Dogfood finding (2026-09-06, first real query through the MCP tool):
    # "where is the build lock acquired" returned four test fixtures named
    # ``build`` as "exact" hits and never the real ``_acquire_build_lock``,
    # because (a) a symbol was kept under the FIRST token that found it, so a
    # later, better match kind on the same symbol was dropped, and (b) one
    # exact hit on a generic word outranked a symbol containing TWO of the
    # query's words. So: a duplicate upgrades its match kind, coverage
    # (how many distinct query words the name contains) ranks first, then
    # match kind, then non-test paths over test paths, then name.
    query_words = list(
        dict.fromkeys(
            _stem(t.lower())
            for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query)
            if t.lower() not in _STOPWORDS
        )
    )
    # _name_words below splits a SYMBOL's name on '_'/camelCase into
    # word-level parts (e.g. "target_symbol" -> ["target", "symbol"]), but
    # query_words is compound-token granularity (regex-captured whole
    # identifiers, e.g. "target_symbol" as ONE token) -- built for
    # substring-based token_coverage, where that granularity is correct.
    # Comparing the two directly makes a fully-relevant exact match score
    # 0.0 (neither "target" nor "symbol" individually is in query_words),
    # so name_match_ratio needs the QUERY split at the same word-level
    # granularity as the symbol side.
    query_words_set = {
        _stem(w, bare_e=True) for w in _name_words(query) if w not in _STOPWORDS
    }
    by_key: dict[tuple[str, str, int], dict] = {}
    for token in _identifier_tokens(query):
        for hit in find_symbols(db_path, token, repo=repo, limit=_CANDIDATE_POOL_PER_TOKEN):
            key = (hit["path"], hit["name"], hit["line_start"])
            kind = _match_kind(hit["name"], token)
            kept = by_key.get(key)
            if kept is None:
                hit["matched_token"] = token
                hit["match_kind"] = kind
                by_key[key] = hit
            elif _MATCH_KIND_RANK[kind] < _MATCH_KIND_RANK[kept["match_kind"]]:
                kept["matched_token"] = token
                kept["match_kind"] = kind
    candidates = list(by_key.values())
    home_git_top = _git_top(repo_root)
    git_top_cache: dict = {}
    for hit in candidates:
        lowered = hit["name"].lower()
        hit["token_coverage"] = sum(1 for w in query_words if w in lowered)
        hit["is_test"] = _is_test_path(hit["path"])
        hit["is_foreign"] = _is_foreign_path(
            repo_root, hit["path"], home_git_top, git_top_cache
        )
        hit["name_match_ratio"] = _name_match_ratio(hit["name"], query_words_set)
        hit["path_match_ratio"] = _path_match_ratio(hit["path"], query_words_set)
    # ``sort_key`` lets a caller that merges several repos rank (and so cut) each repo's candidates
    # in the order the merged answer will use; the default is the single-repo order
    candidates.sort(key=sort_key or hit_sort_key)
    symbol_hits = candidates[:max_symbols]

    annotator = _load_annotator()
    if annotator is not None:
        for hit in symbol_hits:
            try:
                hit["annotation"] = annotator(
                    repo_root, hit["path"], hit["line_start"], hit["line_end"]
                )
            except Exception as exc:  # noqa: BLE001 - enrichment, never the answer
                hit["annotation_error"] = str(exc)

    if memories:
        memory_text = recall_server.recall_search(query, max_chunks=max_chunks)
        memory_hit = "No results found." not in memory_text
    else:
        # the caller looks memories up once itself (an answer merged from several repos)
        memory_text = ""
        memory_hit = False

    return {
        "query": query,
        "symbols": symbol_hits,
        "has_code_hit": bool(symbol_hits),
        "has_memory_hit": memory_hit,
        "memories": memory_text,
    }
