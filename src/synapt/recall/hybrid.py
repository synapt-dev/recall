"""Hybrid search: BM25 + embedding fusion via Reciprocal Rank Fusion.

Replaces the additive embedding boost (score + sim * 3.0) with proper
rank-level fusion that can surface results that BM25 missed entirely.
This is the single biggest quality improvement for paraphrased queries.

RRF formula: score(d) = sum(1 / (k + rank_i(d))) for each ranking i.
See Cormack et al., "Reciprocal Rank Fusion outperforms Condorcet and
individual Rank Learning Methods" (SIGIR 2009).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# RRF constant — controls how much top ranks dominate.
# k=60 is the standard value from the original paper.
RRF_K = 60

# Minimum cosine similarity to include in embedding results.
# Below this, the match is too noisy to be useful.
EMBEDDING_SIM_THRESHOLD = 0.25

# When BM25 returns fewer than this many results, boost embedding weight
# in the fusion to compensate.
SPARSE_RESULT_THRESHOLD = 3


def rrf_merge(
    *ranked_lists: list[tuple[int, float]],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Each input is a list of (item_id, score) sorted by score descending.
    Returns a merged list of (item_id, rrf_score) sorted by rrf_score descending.

    The original scores are used only for ranking within each list —
    RRF produces its own scores based on rank position.
    """
    rrf_scores: dict[int, float] = {}

    for ranked in ranked_lists:
        for rank, (item_id, _score) in enumerate(ranked):
            rrf_scores[item_id] = rrf_scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return merged


def weighted_rrf_merge(
    bm25_ranked: list[tuple[int, float]],
    emb_ranked: list[tuple[int, float]],
    k: int = RRF_K,
    bm25_weight: float = 1.0,
    emb_weight: float = 1.0,
    bm25_floor: int = 0,
) -> list[tuple[int, float]]:
    """Weighted RRF merge between BM25 and embedding results.

    When BM25 returns sparse results (< SPARSE_RESULT_THRESHOLD), the
    embedding weight is automatically increased to compensate.

    ``bm25_floor`` guarantees that the top-N BM25 results always appear
    in the final merged list, even if their RRF score is too low to rank
    naturally.  This prevents the embedding side from completely drowning
    out lexical matches for queries containing rare/specific terms.
    Set via the ``SYNAPT_BM25_FLOOR`` environment variable (default 0).
    """
    # Auto-boost embeddings when BM25 is sparse
    if len(bm25_ranked) < SPARSE_RESULT_THRESHOLD and emb_ranked:
        emb_weight = max(emb_weight, 2.0)

    rrf_scores: dict[int, float] = {}

    for rank, (item_id, _score) in enumerate(bm25_ranked):
        rrf_scores[item_id] = rrf_scores.get(item_id, 0.0) + bm25_weight / (k + rank + 1)

    for rank, (item_id, _score) in enumerate(emb_ranked):
        rrf_scores[item_id] = rrf_scores.get(item_id, 0.0) + emb_weight / (k + rank + 1)

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # BM25 floor: ensure top-N BM25 results appear in merged output.
    # If a top-N BM25 result didn't rank high enough via RRF, append it
    # at the end so it still participates in the final candidate pool.
    if bm25_floor > 0 and bm25_ranked:
        merged_ids = {item_id for item_id, _ in merged}
        floor_ids = [item_id for item_id, _ in bm25_ranked[:bm25_floor]]
        for fid in floor_ids:
            if fid not in merged_ids:
                # Use a tiny positive score so floor items survive downstream
                # ``if s > 0`` filters in the retrieval path.
                merged.append((fid, 1e-9))

    return merged


def embedding_search(
    query_embedding: list[float],
    all_embeddings: dict[int, list[float]],
    limit: int = 50,
    threshold: float = EMBEDDING_SIM_THRESHOLD,
) -> list[tuple[int, float]]:
    """Pure embedding similarity search over pre-loaded embeddings.

    Uses numpy for vectorized cosine similarity when available (~50x faster
    at 3500 chunks, critical at 10K+). Falls back to pure Python otherwise.

    Args:
        query_embedding: The query vector (384-dim).
        all_embeddings: {rowid: embedding_vector} for all indexed chunks.
        limit: Maximum results to return.
        threshold: Minimum cosine similarity to include.

    Returns:
        List of (rowid, cosine_similarity) sorted by similarity descending.
    """
    if not all_embeddings or not query_embedding:
        return []

    try:
        return _embedding_search_numpy(
            query_embedding, all_embeddings, limit, threshold,
        )
    except ImportError:
        pass

    from synapt.recall.embeddings import cosine_similarity

    results: list[tuple[int, float]] = []
    for rowid, emb in all_embeddings.items():
        sim = cosine_similarity(query_embedding, emb)
        if sim >= threshold:
            results.append((rowid, sim))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:limit]


def _embedding_search_numpy(
    query_embedding: list[float],
    all_embeddings: dict[int, list[float]],
    limit: int,
    threshold: float,
) -> list[tuple[int, float]]:
    """Vectorized embedding search using numpy.

    Builds a (N, D) matrix from the embedding dict, computes all cosine
    similarities in one vectorized operation, then filters and sorts.
    """
    import numpy as np

    if not all_embeddings or limit <= 0:
        return []

    rowids = list(all_embeddings.keys())
    matrix = np.array([all_embeddings[r] for r in rowids], dtype=np.float32)

    query = np.array(query_embedding, dtype=np.float32)

    # Dimension mismatch usually indicates a model change — warn and truncate
    if query.shape[0] != matrix.shape[1]:
        min_dim = min(query.shape[0], matrix.shape[1])
        logger.warning(
            "Embedding dimension mismatch: query=%d, stored=%d; truncating to %d",
            query.shape[0], matrix.shape[1], min_dim,
        )
        query = query[:min_dim]
        matrix = matrix[:, :min_dim]

    # Cosine similarity: dot(q, M^T) / (||q|| * ||M||)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return []
    row_norms = np.linalg.norm(matrix, axis=1)

    # Avoid division by zero for zero-norm embeddings
    valid = row_norms > 0
    sims = np.zeros(len(rowids), dtype=np.float32)
    sims[valid] = matrix[valid] @ query / (row_norms[valid] * query_norm)

    # Filter by threshold and get top-k
    mask = sims >= threshold
    if not mask.any():
        return []

    indices = np.where(mask)[0]
    masked_sims = sims[indices]

    # Partial sort for top-k (faster than full sort for large arrays)
    if len(indices) > limit:
        top_k_idx = np.argpartition(masked_sims, -limit)[-limit:]
        top_k_idx = top_k_idx[np.argsort(masked_sims[top_k_idx])[::-1]]
    else:
        top_k_idx = np.argsort(masked_sims)[::-1]

    return [(rowids[indices[i]], float(masked_sims[i])) for i in top_k_idx]


def embedding_search_numpy(
    query_embedding: list[float],
    matrix: "np.ndarray",
    rowids: list[int],
    limit: int = 50,
    threshold: float = EMBEDDING_SIM_THRESHOLD,
) -> list[tuple[int, float]]:
    """Embedding search against a pre-built numpy matrix.

    Same semantics as :func:`embedding_search` but skips the per-query
    dict-to-numpy conversion.  For large indexes (48K+ chunks), this
    avoids rebuilding the (N, 384) matrix on every query.

    Args:
        query_embedding: The query vector.
        matrix: Pre-built ``(N, D)`` float32 embedding matrix.
        rowids: Rowid list aligned with matrix rows.
        limit: Maximum results to return.
        threshold: Minimum cosine similarity to include.
    """
    import numpy as np

    if matrix.shape[0] == 0 or not query_embedding or limit <= 0:
        return []

    query = np.array(query_embedding, dtype=np.float32)

    if query.shape[0] != matrix.shape[1]:
        min_dim = min(query.shape[0], matrix.shape[1])
        logger.warning(
            "Embedding dimension mismatch: query=%d, stored=%d; truncating to %d",
            query.shape[0], matrix.shape[1], min_dim,
        )
        query = query[:min_dim]
        matrix = matrix[:, :min_dim]

    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return []
    row_norms = np.linalg.norm(matrix, axis=1)

    valid = row_norms > 0
    sims = np.zeros(len(rowids), dtype=np.float32)
    sims[valid] = matrix[valid] @ query / (row_norms[valid] * query_norm)

    mask = sims >= threshold
    if not mask.any():
        return []

    indices = np.where(mask)[0]
    masked_sims = sims[indices]

    if len(indices) > limit:
        top_k_idx = np.argpartition(masked_sims, -limit)[-limit:]
        top_k_idx = top_k_idx[np.argsort(masked_sims[top_k_idx])[::-1]]
    else:
        top_k_idx = np.argsort(masked_sims)[::-1]

    return [(rowids[indices[i]], float(masked_sims[i])) for i in top_k_idx]


# ---------------------------------------------------------------------------
# Query intent classification
# ---------------------------------------------------------------------------

# Patterns for each intent type
_FACTUAL_PATTERNS = re.compile(
    r"\b(what\s+(is|are|was|were|does|did)|what\s+\w+\s+(is|are|was|were|did|does|has|have)|"
    r"which|who\s+(is|are|was|were|does|did)|"
    r"where\s+(is|are|does|did)|"
    r"how\s+(many|much|old|long|often)|port|version|url|endpoint|config|setting|"
    r"api\s+key|database|schema|table|"
    r"favou?rite|prefer|name[ds]?|"
    # Inference about personality/traits — need knowledge nodes
    r"would\s+\w+\s+(?:\w+\s+)?(be|enjoy|like|want|have|prefer|consider|pursue|go|live|move)|"
    r"does\s+\w+\s+(live|have|enjoy|like|prefer|own|wish|want|love|need|know|think|believe|feel)|"
    r"does\s+\w+'?s?\s+(?:\w+\s+)?(?:employ|wish|want|love|need)|"
    r"what\s+(?:might|would|could)\s+\w+'?s?\s+\w+\s+(?:\w+\s+)?be|"
    r"what\s+\w+\s+(?:might|would)\s+\w+\s+(?:pursue|do|be|have|enjoy|cause)|"
    r"what\s+attributes|what\s+personality|what\s+traits|"
    r"what\s+(?:might|would|could)\s+\w+\s+(?:pursue|do|be|enjoy|help)|"
    r"is\s+it\s+likely\s+that|"
    # Yes/no factual questions about people
    r"(?:did|was|is|are)\s+\w+\s+(?:married|single|alive|religious|patriotic|happy|lonely|feeling|fan)|"
    r"did\s+\w+\s+(?:have|study|want|go|live|enjoy|play)|"
    # "Did X and Y verb" — compound subjects
    r"did\s+\w+\s+and\s+\w+\s+(?:study|play|go|work|meet|live|share|have|visit)|"
    # "Why didn't/doesn't X" — causal questions needing knowledge
    r"why\s+(?:didn|doesn|don|won|can|isn|wasn)'?t\s+\w+|"
    # "Are X and Y [predicate]" — comparison/factual
    r"are\s+\w+\s+and\s+\w+\s+\w+|"
    # "What [adj] [noun] is/was X" — 2-word gap between what and verb
    r"what\s+\w+\s+\w+\s+(?:is|was|are|were)\s+\w+|"
    # "Is the [noun] who" — identity questions
    r"is\s+the\s+\w+\s+who|"
    # Inference with context prefix — require "the" or multi-word continuation
    r"(?:based\s+on|considering|in\s+light\s+of)\s+(?:the|their|his|her|our)\s+\w+|"
    # Modal questions — "What can/could/would [person] do"
    # Exclude impersonal pronouns and common verbs (go, be, happen, etc.)
    r"what\s+(?:\w+\s+){0,2}(?:can|could|would)\s+(?!I\b|it\b|we\b|you\b|they\b|that\b|this\b|go\b|be\b|do\b|get\b|have\b|happen\b|help\b|cause\b|make\b|work\b|stop\b|change\b|lead\b|take\b|turn\b|break\b|fail\b)\w{2,}|"
    # "What X wouldn't" — negative conditionals
    r"what\s+\w+\s+wouldn'?t|"
    # "How did/does [person]" — personal event/behavior questions
    # Exclude impersonal subjects and common-noun suffixes (-ment, -tion, etc.)
    r"how\s+did\s+(?!we\b|it\b|they\b|that\b|this\b|the\b)\w{2,}(?<!ment)(?<!tion)(?<!sion)(?<!ness)(?<!ance)(?<!ence)(?<!ing)|"
    r"how\s+does\s+(?!it\b|they\b|that\b|this\b|the\b)\w{2,}(?<!ment)(?<!tion)(?<!sion)(?<!ness)(?<!ance)(?<!ence)(?<!ing)|"
    # "What inspired/motivated/made X" — causal personal questions
    r"what\s+(?:inspired|motivated|sparked|made)\s+\w+|"
    r"what\s+(?:gave|helps|fuels|gives)\s+\w+|"
    # "Have X and Y [done something]" — compound subject factual
    r"have\s+\w+\s+and\s+\w+)\b",
    re.IGNORECASE,
)

_TEMPORAL_PATTERNS = re.compile(
    r"\b(when\s+(is|was|did|does|were|will|has|have)|"
    r"how\s+(long|recently)|how\s+many\s+(days|weeks|months|years)|"
    r"first\s+time|last\s+time|most\s+recent|"
    r"ago|yesterday|today|recently|lately|"
    r"last\s+(week|month|year|time)|next\s+(week|month)|this\s+(week|month|year)|"
    r"between\s+\w+\s+and|since\s+\w+|before\s+\w+|during\s+\w+|"
    r"what\s+(date|day|month|year|time)|"
    r"chronolog|timeline|at\s+what\s+point|"
    r"evolv\w*|progression|progressed|"
    r"recurring|across\s+sessions?|across\s+conversations?|over\s+time)\b",
    re.IGNORECASE,
)

_DEBUG_PATTERNS = re.compile(
    r"\b(error|bug|crash|fail|broke|broken|issue|problem|fix|debug|"
    r"traceback|exception|stack\s*trace|segfault|oom|timeout|"
    r"why\s+(did|does|is|was)|what\s+went\s+wrong)\b",
    re.IGNORECASE,
)

_DECISION_PATTERNS = re.compile(
    r"\b(decisions?|cho(?:se|sen|ose|osing)|choices?|switch(?:ed|ing)?|"
    r"pick(?:ed|ing)?|select(?:ed|ing)?|opt(?:ed|ing)?\s+for|"
    r"tradeoffs?|trade.offs?|versus|"
    r"strategic|pivot(?:ed|ing)?)\b"
    r"|\bvs\b",
    re.IGNORECASE,
)

_STATUS_PATTERNS = re.compile(
    r"\b("
    r"what(?:'s|\s+is)?\s+(?:pending|left|remaining|next)"
    r"|what\s+should\s+(?:i|we)\s+do\s+next"
    r"|what\s+do\s+(?:i|we)\s+need\s+to\s+do"
    r"|what\s+still\s+needs?\s+to\s+be\s+done"
    r"|what\s+remains?\s+to\s+do"
    r"|next\s+steps?"
    r"|follow[- ]?ups?"
    r"|open\s+items?"
    r"|outstanding\s+tasks?"
    r"|todo\b|to-do\b"
    r"|pending\s+work"
    r"|what\s+is\s+the\s+status"
    r")\b",
    re.IGNORECASE,
)

_EXPLORATORY_PATTERNS = re.compile(
    r"\b(how\s+did\s+we|what\s+did\s+we|tried|approach|strategy|"
    r"alternative|consider|experiment|explore|"
    r"history\s+of|evolution\s+of|what\s+happened|tell\s+me\s+about)\b",
    re.IGNORECASE,
)

_PROCEDURAL_PATTERNS = re.compile(
    r"\b(how\s+(do|to|should)|steps?|process|workflow|procedure|"
    r"deploy(?:ed|ing|s)?|setup|install(?:ed|ing|s)?|configur(?:e|ed|ing|es)|migrat(?:e|ed|ing|ion)|run|build|test)\b",
    re.IGNORECASE,
)

# Aggregation queries need facts scattered across multiple sessions:
# "What activities does Melanie partake in?", "Where has John camped?",
# "What do Joanna and Nate both have in common?", "What are Maria's dogs' names?"
_AGGREGATION_PATTERNS = re.compile(
    r"\b("
    # "What has X done" / "What did X do" / "What does X do"
    # Exclude "we/our/I/you" subjects — those are exploratory, not aggregation.
    r"what\s+(?:has|did|does|do)\s+(?!we\b|our\b|i\b|you\b)\w+\s+\w+"
    # "What X has Y done" / "What X does Y do" (1 intermediate word)
    r"|what\s+\S+\s+(?:has|did|does|have)\s+\w+\s+\w+"
    # "What X Y has Z done" (2 intermediate words: "What martial arts has John done")
    r"|what\s+\S+\s+\S+\s+(?:has|did|does|have)\s+\w+"
    # "What X have Y done" plural
    r"|what\s+\S+\s+have\s+\w+\s+\w+"
    # "Where has X done" / "Which X has Y visited"
    r"|where\s+has\s+\w+\s+\w+|which\s+\S+\s+(?:has|have)\s+\w+"
    # "both" / "in common" / "share" patterns (require "have/do" context)
    r"|both\s+\w+\s+in\s+common|have\s+in\s+common|do\s+\w+\s+both"
    r"|both\s+\w+ed|what\s+do\s+\w+\s+and\s+\w+\s+(?:both|have)"
    r"|(?:have|has|do|does)\s+in\s+common"
    # "What are X's Y" (pets, names, hobbies)
    r"|what\s+are\s+\w+'s\s+\w+"
    # "What do X's Y like/do" (possessive subject)
    r"|what\s+do\s+\w+'s\s+\w+"
    # "How many X" (counting)
    r"|how\s+many\s+\w+\s+(?:has|does|did|have)\s+\w+"
    r"|how\s+many\s+times|how\s+many\s+\w+\s+does"
    # "What types/kinds of X"
    r"|what\s+(?:types?|kinds?|sorts?)\s+of"
    # "What X is/are important/special to Y" (require adjective + "to" + proper noun)
    r"|what\s+\w+\s+(?:is|are)\s+(?:important|special|meaningful|significant|dear)\s+to\s+\w+"
    # "Who supported/helped X when" (aggregation of supporters/people)
    r"|who\s+(?:supported|helped|joined|accompanied|visited)\s+\w+\s+when"
    # "In what ways" patterns
    r"|in\s+what\s+ways"
    # "What X has Y" with aggregation verbs
    r"|what\s+\w+\s+(?:has|did|have)\s+\w+\s+(?:participated|attended|visited|done|made|taken|bought|read|seen|played|written|painted|cooked|practiced|adopted)"
    # Inferential multi-hop: "Would X be/enjoy/prefer/want" — these need
    # gathering multiple facts about a person to reason about.
    # Exclude pronouns (you/he/she/they/it/we/I) to avoid false matches.
    r"|would\s+(?!you\b|he\b|she\b|they\b|it\b|we\b|i\b)\w+\s+(?:be\b|enjoy|prefer|like|want|consider)"
    r"|would\s+(?!you\b|he\b|she\b|they\b|it\b|we\b|i\b)\w+\s+\w+\s+(?:be\b|enjoy|prefer|like|want)"
    # "What might X's Y be" / "What could X do"
    r"|what\s+(?:might|could|would)\s+\w+'?s?\s+\w+"
    # "What attributes/traits/personality describe X"
    r"|what\s+(?:attributes?|traits?|personality|characteristics?)\s+(?:describe|of)\s+\w+"
    # "Is it likely that X" / "Is X likely to"
    r"|is\s+(?:it\s+)?likely\s+that\s+\w+"
    # "What advice might X give" / "Considering X, what"
    r"|considering\s+(?:their|his|her|the)\s+\w+"
    # "What X could/would Y" (e.g., "What career could Andrew pursue")
    r"|what\s+\w+\s+(?:could|would|might)\s+\w+\s+\w+"
    # "Based on X, what/which" (requires gathering facts to infer)
    r"|based\s+on\s+(?:the\s+)?(?:conversation|their|his|her|\w+'s)"
    # "Who is X?" when X is a name (needs all mentions)
    r"|who\s+is\s+[A-Z]\w+"
    r")\b",
    re.IGNORECASE,
)

# Code-level queries: about specific code, files, functions, implementations.
# These need raw transcript chunks with file associations, not abstract knowledge.
_CODE_PATTERNS = re.compile(
    r"\b("
    # File extensions in query
    r"\w+\.(?:py|rs|ts|tsx|js|jsx|go|java|rb|c|cpp|h|sql|yaml|yml|toml|json|sh)\b"
    # snake_case identifiers (3+ chars, at least one underscore)
    r"|[a-z]\w*_\w+(?:_\w+)*"
    # Code-specific terms
    r"|implement(?:ed|s|ation|ing)"
    r"|(?:the|this|that|a|what|which)\s+(?:module|class|function|method)"
    r"|refactor(?:ed|ing|s)?"
    r"|codebase|source\s+code"
    r"|(?:how\s+is|how\s+does|how\s+do)\s+(?:the\s+)?\w+\s+implement"
    r")\b",
    re.IGNORECASE,
)

# CamelCase identifiers need case-sensitive matching (IGNORECASE would
# match every word). Checked separately and added to the code score.
_CAMELCASE_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+")

# Project-level queries: about roadmap, sprints, milestones, priorities, initiatives.
# These need knowledge nodes, journal entries, and high-level summaries.
_PROJECT_PATTERNS = re.compile(
    r"\b("
    r"roadmaps?|backlogs?|milestones?|sprints?"
    r"|priorit(?:y|ies|ize|ized)"
    r"|initiatives?|goals?|objectives?"
    r"|ship(?:ped|ping)?\s+(?:in|this|last|during)"
    r"|release\s+(?:plan|schedule|notes)"
    r"|what\s+did\s+we\s+(?:ship|release|deliver|accomplish|complete)"
    r"|in\s+progress"
    r"|blocke[dr]|blocking"
    r"|scoped?|requirements?"
    r"|stakeholders?|deadlines?"
    r")\b",
    re.IGNORECASE,
)


def classify_query_intent(query: str) -> str:
    """Classify a search query into an intent category.

    Returns one of:
        "temporal"    — When something happened, time-based queries
        "factual"     — Looking up a specific fact (config value, version, etc.)
        "debug"       — Investigating an error or failure
        "decision"    — What was chosen and why (product/business/technical)
        "status"      — What is still pending / what should happen next
        "exploratory" — Understanding what was tried, general exploration
        "procedural"  — How to do something (steps, workflow)
        "aggregation" — Gathering scattered facts across multiple sessions
        "code"        — About specific code, files, functions, implementations
        "project"     — About roadmap, sprints, milestones, priorities
        "general"     — Default when no clear intent detected

    The classification is used to weight search strategies:
    - temporal → raw transcript evidence, low knowledge boost
    - factual → knowledge nodes first, then FTS
    - debug → recent sessions weighted heavily
    - decision → journal entries preferred over knowledge nodes
    - exploratory → clusters and timeline, broad search
    - procedural → knowledge nodes + cluster summaries
    - aggregation → broad entity search, moderate knowledge boost
    - code → file-associated chunks, low knowledge boost
    - project → knowledge nodes + journal, high semantic weight
    - general → balanced hybrid search
    """
    # Code identifiers (snake_case, file extensions) are strong signals.
    # CamelCase alone is ambiguous (could be product names like RevenueCat),
    # so it only counts when another code keyword is present.
    code_keywords = len(_CODE_PATTERNS.findall(query))
    code_identifiers = len(_CAMELCASE_PATTERN.findall(query))
    snake_matches = len(re.findall(r"\b[a-z]\w*_\w+(?:_\w+)*\b", query))
    ext_matches = len(re.findall(
        r"\b\w+\.(?:py|rs|ts|tsx|js|jsx|go|java|rb|c|cpp|h|sql|yaml|yml|toml|json|sh)\b",
        query, re.IGNORECASE,
    ))
    # snake_case and file extensions are unambiguous code (2x weight)
    code_score = code_keywords + (snake_matches + ext_matches) * 2
    # CamelCase always counts (1 point) but only gets bonus weight when
    # paired with other code signals. Prevents "Stripe vs RevenueCat"
    # from being classified as code (CamelCase alone = 1 point, which
    # ties with decision's "vs" but decision wins on priority).
    code_score += code_identifiers
    if code_keywords > 0 or snake_matches > 0 or ext_matches > 0:
        code_score += code_identifiers  # bonus for paired CamelCase

    scores = {
        "temporal": len(_TEMPORAL_PATTERNS.findall(query)),
        "factual": len(_FACTUAL_PATTERNS.findall(query)),
        "debug": len(_DEBUG_PATTERNS.findall(query)),
        "decision": len(_DECISION_PATTERNS.findall(query)),
        "status": len(_STATUS_PATTERNS.findall(query)),
        "exploratory": len(_EXPLORATORY_PATTERNS.findall(query)),
        "procedural": len(_PROCEDURAL_PATTERNS.findall(query)),
        "aggregation": len(_AGGREGATION_PATTERNS.findall(query)),
        "code": code_score,
        "project": len(_PROJECT_PATTERNS.findall(query)),
    }

    # Priority order determines tie-breaking. More specific intents win:
    # - status/decision first (most specific)
    # - aggregation/temporal before exploratory (existing behavior)
    # - exploratory before debug ("solve the problem" = exploratory, not debug)
    # - debug before code (error messages shouldn't be classified as code)
    # - code/project before procedural/factual
    priority = [
        "status", "decision",
        "aggregation", "temporal",
        "exploratory", "debug",
        "code", "project",
        "procedural", "factual",
    ]
    best_score = max(scores.values())
    if best_score == 0:
        return "general"
    for intent in priority:
        if scores[intent] == best_score:
            return intent
    return "general"


def intent_search_params(intent: str) -> dict:
    """Return search parameter adjustments based on query intent.

    These override/adjust the default search parameters to better match
    the type of information being sought.
    """
    if intent == "temporal":
        return {
            "knowledge_boost": 0.5,    # De-prioritize knowledge — temporal needs sequences
            "half_life": 0.0,          # No recency decay — all timeframes matter
            "emb_weight": 1.0,         # Balanced
            "max_knowledge": 3,        # Cap knowledge — temporal needs raw transcript
        }
    elif intent == "factual":
        return {
            "knowledge_boost": 3.0,    # Heavily weight knowledge nodes
            "half_life": 90.0,         # Older facts still relevant
            "emb_weight": 1.5,         # Semantic matching important
        }
    elif intent == "debug":
        return {
            "knowledge_boost": 1.0,    # Normal knowledge weight
            "half_life": 30.0,         # Moderate recency — recent errors matter but not exclusively
            "emb_weight": 0.8,         # Exact terms matter more for errors
            "max_knowledge": 5,        # Cap knowledge — raw error traces matter more
        }
    elif intent == "decision":
        return {
            "knowledge_boost": 0.8,    # De-boost knowledge — prefer raw journal entries
            "half_life": 30.0,         # Decisions are timeless but recent ones matter
            "emb_weight": 1.5,         # Semantic matching important
            "max_knowledge": 3,        # Cap knowledge — journal entries preferred
        }
    elif intent == "status":
        return {
            "knowledge_boost": 0.6,    # Prefer raw journal next_steps over distilled facts
            "half_life": 14.0,         # Pending work is strongly recency-sensitive
            "emb_weight": 1.5,         # Keep semantic matching available in full search
            "max_knowledge": 2,        # Leave room for journal evidence
        }
    elif intent == "exploratory":
        return {
            "knowledge_boost": 1.5,    # Knowledge somewhat boosted
            "half_life": 60.0,         # Moderate recency
            "emb_weight": 2.0,         # Semantic matching very important
        }
    elif intent == "procedural":
        return {
            "knowledge_boost": 2.5,    # Knowledge highly relevant
            "half_life": 90.0,         # Procedures don't expire quickly
            "emb_weight": 1.2,         # Moderate semantic
        }
    elif intent == "aggregation":
        return {
            "knowledge_boost": 2.5,    # High — knowledge nodes contain extracted facts
                                       # that directly answer inferential questions.
                                       # A/B test showed 1.5 hurt vs factual's 3.0.
            "half_life": 0.0,          # All timeframes matter for aggregation
            "emb_weight": 2.0,         # Semantic matching finds scattered mentions
        }
    elif intent == "code":
        return {
            "knowledge_boost": 0.5,    # Low — raw transcript chunks with file context matter
            "half_life": 30.0,         # Moderate recency
            "emb_weight": 0.8,         # Exact terms matter more for code
            "max_knowledge": 2,        # Cap knowledge — leave room for code chunks
        }
    elif intent == "project":
        return {
            "knowledge_boost": 3.0,    # High — decisions, patterns, project facts
            "half_life": 60.0,         # Project context is broadly relevant
            "emb_weight": 1.5,         # Semantic matching for abstract queries
        }
    else:  # general
        return {
            "knowledge_boost": 2.0,    # Default knowledge boost
            "half_life": 60.0,         # Default recency
            "emb_weight": 1.0,         # Balanced
        }


def augment_query_for_intent(query: str, intent: str) -> str:
    """Expand intent-specific queries with retrieval-friendly synonyms.

    This is intentionally narrow. It exists to help lexical retrieval hit the
    journal surfaces we already store, especially ``Next steps:`` entries,
    when users ask paraphrased status questions like "what's pending?".
    """
    if intent != "status":
        return query
    extras = "next steps pending remaining left todo follow up"
    return f"{query} {extras}"


# ---------------------------------------------------------------------------
# Cluster durability classification
# ---------------------------------------------------------------------------

_DURABLE_SIGNALS = re.compile(
    r"\b("
    r"decid(?:ed|ing|es?)|decision|chose|chosen|select(?:ed|ing)|adopted"
    r"|agreed|agreement|policy|policies"
    r"|convention|standard|established|rule"
    r"|architect(?:ure|ed|ing)|design(?:ed|ing)?"
    r"|milestone|shipped|released|launched|deployed"
    r"|version\s+\d|v\d+\.\d+"
    r"|requirement|constraint|scope"
    r"|configur(?:ed|ing|ation|es?)"
    r"|pattern|principle|philosophy"
    r"|strategic|roadmap|initiative|priority"
    r"|benchmark|evaluation|score|result"
    r")\b",
    re.IGNORECASE,
)

_EPHEMERAL_SIGNALS = re.compile(
    r"\b("
    r"debug(?:ging|ged|s)?|troubleshoot(?:ing|ed)?"
    r"|investigat(?:ing|ed|es?)|fix(?:ing|ed)?\s+(?:the|a|an)"
    r"|check(?:ing|ed)?\s+(?:the|a|if|whether)"
    r"|read(?:ing)?\s+(?:the|a|file|code|source)"
    r"|look(?:ing|ed)?\s+at"
    r"|navigat(?:ing|ed)"
    r"|refactor(?:ing|ed)"
    r"|trie[ds]?\s+(?:to|a|the|running|adding|using)"
    r"|let\s+me|I'll\s+(?:check|look|read|try)"
    r"|traceback|stack\s*trace|exception\s+in"
    r"|moving\s+(?:to|on|the)|switching\s+to"
    r"|updating?\s+(?:the|a|imports?|tests?)"
    r"|running\s+(?:tests?|the|a)"
    r"|cleaning\s+up"
    r")\b",
    re.IGNORECASE,
)


def classify_cluster_durability(topic: str, summary: str) -> str:
    """Classify a cluster as durable, ephemeral, or mixed.

    Durable clusters contain decisions, architecture, milestones, or policies
    that have lasting value. Ephemeral clusters contain debugging steps,
    file navigation, and coding narration that lose relevance quickly.

    Returns:
        "durable", "ephemeral", or "mixed"
    """
    text = f"{topic} {summary}"
    if not text.strip():
        return "ephemeral"

    durable_count = len(_DURABLE_SIGNALS.findall(text))
    ephemeral_count = len(_EPHEMERAL_SIGNALS.findall(text))

    if durable_count > 0 and ephemeral_count > 0:
        # Both signals present: if durable signals dominate, it's durable
        # (a debugging session that led to a decision is durable)
        if durable_count > ephemeral_count:
            return "durable"
        return "mixed"
    elif durable_count > 0:
        return "durable"
    elif ephemeral_count > 0:
        return "ephemeral"
    else:
        # No clear signals: default to ephemeral (conservative)
        return "ephemeral"


# ---------------------------------------------------------------------------
# Temporal date extraction
# ---------------------------------------------------------------------------

# Relative time expressions
_RELATIVE_TIME_PATTERNS = [
    (re.compile(r"\byesterday\b", re.I), lambda now: (now - timedelta(days=1), now)),
    (re.compile(r"\btoday\b", re.I), lambda now: (now, now + timedelta(days=1))),
    (re.compile(r"\blast\s+week\b", re.I), lambda now: (now - timedelta(weeks=1), now)),
    (re.compile(r"\blast\s+month\b", re.I), lambda now: (now - timedelta(days=30), now)),
    (re.compile(r"\b(\d+)\s+days?\s+ago\b", re.I), None),  # handled specially
    (re.compile(r"\b(\d+)\s+weeks?\s+ago\b", re.I), None),
    (re.compile(r"\bthis\s+week\b", re.I), lambda now: (now - timedelta(days=now.weekday()), now + timedelta(days=1))),
]

# Absolute date pattern: "March 5th", "2026-03-05", "March 5, 2026"
_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_DAY_PATTERN = re.compile(
    r"\b(" + "|".join(_MONTH_NAMES.keys()) + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
    r"(?:\s*,?\s*(\d{4}))?\b",
    re.I,
)
_MONTH_DAY_AND_DAY_PATTERN = re.compile(
    r"\b(" + "|".join(_MONTH_NAMES.keys()) + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
    r"\s+and\s+(\d{1,2})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?\b",
    re.I,
)
_ISO_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONTH_ONLY_PATTERN = re.compile(
    r"\b(?:in|during)\s+(" + "|".join(_MONTH_NAMES.keys()) + r")"
    r"(?:\s+(\d{4}))?\b",
    re.I,
)
_YEAR_ONLY_PATTERN = re.compile(r"\bin\s+(\d{4})\b", re.I)
_BETWEEN_MONTHS_PATTERN = re.compile(
    r"\bbetween\s+(" + "|".join(_MONTH_NAMES.keys()) + r")"
    r"(?:\s+(\d{4}))?\s+and\s+(" + "|".join(_MONTH_NAMES.keys()) + r")"
    r"(?:\s+(\d{4}))?\b",
    re.I,
)
_SINCE_MONTH_PATTERN = re.compile(
    r"\b(?:since|after)\s+(" + "|".join(_MONTH_NAMES.keys()) + r")"
    r"(?:\s+(\d{4}))?\b",
    re.I,
)
_BEFORE_MONTH_PATTERN = re.compile(
    r"\bbefore\s+(" + "|".join(_MONTH_NAMES.keys()) + r")"
    r"(?:\s+(\d{4}))?\b",
    re.I,
)
_LAST_N_MONTHS_PATTERN = re.compile(r"\blast\s+(\d+)\s+months?\b", re.I)


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _add_months(dt: datetime, months: int) -> datetime:
    total_months = dt.year * 12 + (dt.month - 1) + months
    year = total_months // 12
    month = total_months % 12 + 1
    return _month_start(year, month)


def _month_number(month_name: str) -> int | None:
    return _MONTH_NAMES.get(month_name.lower())


def _default_year(month: int | None, now: datetime, day: int | None = None) -> int:
    """The year a month named WITHOUT a year refers to: the most recent one not after `now`.

    A person asking in January 2024 about "December" means December 2023; defaulting to now.year pointed
    at December 2024, a month that had not happened, and no chunk could match it. The current month (and,
    with a day, today and any earlier day this year) stays in the current year.
    """
    if month is None:
        return now.year
    if day is None:
        later = month > now.month
    else:
        later = (month, day) > (now.month, now.day)
    return now.year - 1 if later else now.year


def extract_temporal_range(
    query: str,
    now: datetime | None = None,
) -> tuple[str | None, str | None]:
    """Extract a date range from temporal expressions in a query.

    Returns (after, before) as ISO 8601 date strings, or (None, None)
    if no temporal expression is detected.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    # Check relative time patterns
    for pattern, handler in _RELATIVE_TIME_PATTERNS:
        match = pattern.search(query)
        if not match:
            continue

        if handler is not None:
            start, end = handler(now)
            return (
                start.strftime("%Y-%m-%d"),
                end.strftime("%Y-%m-%d"),
            )

        # N days/weeks ago
        n = int(match.group(1))
        if "week" in match.group(0).lower():
            start = now - timedelta(weeks=n)
        else:
            start = now - timedelta(days=n)
        return (start.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"))

    match = _LAST_N_MONTHS_PATTERN.search(query)
    if match:
        months = int(match.group(1))
        start = _add_months(now, -months)
        return (start.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d"))

    # Check "Month Day and Day[, Year]" before the single-day pattern so the
    # trailing year applies to the whole range, not only the second day.
    match = _MONTH_DAY_AND_DAY_PATTERN.search(query)
    if match:
        month_name = match.group(1).lower()
        start_day = int(match.group(2))
        end_day = int(match.group(3))
        year = int(match.group(4)) if match.group(4) else now.year
        month = _MONTH_NAMES.get(month_name)
        if month and 1 <= start_day <= 31 and start_day <= end_day <= 31:
            try:
                start = datetime(year, month, start_day, tzinfo=timezone.utc)
                end = datetime(year, month, end_day, tzinfo=timezone.utc) + timedelta(days=1)
                return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
            except ValueError:
                pass

    # Check "Month Day[, Year]" pattern
    match = _MONTH_DAY_PATTERN.search(query)
    if match:
        month_name = match.group(1).lower()
        day = int(match.group(2))
        year = int(match.group(3)) if match.group(3) else now.year
        month = _MONTH_NAMES.get(month_name)
        if month and 1 <= day <= 31:
            try:
                dt = datetime(year, month, day, tzinfo=timezone.utc)
                return (
                    dt.strftime("%Y-%m-%d"),
                    (dt + timedelta(days=1)).strftime("%Y-%m-%d"),
                )
            except ValueError:
                pass  # Invalid date (e.g., Feb 30)

    match = _BETWEEN_MONTHS_PATTERN.search(query)
    if match:
        start_month = _month_number(match.group(1))
        end_month = _month_number(match.group(3))
        start_year = int(match.group(2)) if match.group(2) else None
        end_year = int(match.group(4)) if match.group(4) else None
        if start_month and end_month:
            if start_year is None and end_year is None:
                start_year = _default_year(start_month, now)
                end_year = start_year + 1 if start_month > end_month else start_year
            elif start_year is None:
                start_year = end_year if start_month <= end_month else end_year - 1
            elif end_year is None:
                end_year = start_year if start_month <= end_month else start_year + 1
            start = _month_start(start_year, start_month)
            end = _add_months(_month_start(end_year, end_month), 1)
            return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

    match = _SINCE_MONTH_PATTERN.search(query)
    if match:
        month = _month_number(match.group(1))
        year = int(match.group(2)) if match.group(2) else _default_year(month, now)
        if month:
            start = _month_start(year, month)
            return (start.strftime("%Y-%m-%d"), None)

    match = _BEFORE_MONTH_PATTERN.search(query)
    if match:
        month = _month_number(match.group(1))
        year = int(match.group(2)) if match.group(2) else _default_year(month, now)
        if month:
            end = _month_start(year, month)
            return (None, end.strftime("%Y-%m-%d"))

    match = _MONTH_ONLY_PATTERN.search(query)
    if match:
        month = _month_number(match.group(1))
        year = int(match.group(2)) if match.group(2) else _default_year(month, now)
        if month:
            start = _month_start(year, month)
            end = _add_months(start, 1)
            return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

    match = _YEAR_ONLY_PATTERN.search(query)
    if match:
        year = int(match.group(1))
        start = _month_start(year, 1)
        end = _month_start(year + 1, 1)
        return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))

    # Check ISO date pattern
    match = _ISO_DATE_PATTERN.search(query)
    if match:
        date_str = match.group(1)
        try:
            dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
            return (
                dt.strftime("%Y-%m-%d"),
                (dt + timedelta(days=1)).strftime("%Y-%m-%d"),
            )
        except ValueError:
            pass

    return (None, None)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

# Common question words and stop words that look like proper nouns at
# sentence start but aren't entities.
_NON_ENTITY_WORDS = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "has", "have", "had",
    "the", "a", "an", "and", "or", "but", "not", "no", "so", "if",
    "would", "could", "should", "will", "can", "may", "might",
    "likely", "still", "also", "yet", "ever", "never",
    "in", "on", "at", "to", "for", "of", "with", "from", "by", "about",
})

# Match capitalized words and possessives (e.g., "Caroline's", "Dr. Seuss")
_ENTITY_PATTERN = re.compile(r"\b([A-Z][a-z]+(?:'s)?)\b")


def extract_entities(query: str) -> set[str]:
    """Extract likely entity names (proper nouns) from a query.

    Returns a set of lowercased entity strings. Uses capitalization as the
    primary signal — words starting with uppercase that aren't common
    question/stop words are treated as entities.

    Examples:
        "What is Caroline's identity?" → {"caroline"}
        "Where has Melanie camped?" → {"melanie"}
        "What books has Dr. Seuss written?" → {"seuss"}
    """
    matches = _ENTITY_PATTERN.findall(query)
    entities: set[str] = set()
    for m in matches:
        # Strip possessive suffix for matching
        clean = m[:-2].lower() if m.endswith("'s") else m.lower()
        if clean not in _NON_ENTITY_WORDS and len(clean) > 1:
            entities.add(clean)
    return entities
