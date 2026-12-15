"""A NEW save names its closest earlier node and the call that flags it; nothing is queued.

Before this, a save that contradicted an active node said nothing: both stayed active until a search
happened to return them together. A pending row at save time was tried and measured: on 120 sampled saves of
a real 7,763-node store the co-retrieval floor (0.40) named a node for 91% of saves, 41 per save, and no
cosine threshold separates a contradiction from a restatement. So recall_save appends one line to its reply
for a NEW node: the single closest earlier node of the same category (low keyword overlap, cosine at or above
SAVE_NEIGHBOR_FLOOR) and the exact recall_contradict call that flags it. The writer judges; no row is queued.
"""

from unittest.mock import patch

_DIM = 384


def _pad(x):
    return x + [0.0] * (_DIM - len(x))


VEC_A = _pad([1.0, 0.0])
VEC_B = _pad([0.95, 0.312])      # cos(A, B) about 0.95: above the floor
VEC_C = _pad([0.70, 0.714])      # cos(A, C) about 0.70: above the floor, below B
VEC_M = _pad([0.5, 0.866])       # cos(A, M) about 0.50: above the co-retrieval floor, BELOW the save floor
VEC_U = _pad([-0.05, 1.0])       # cos(A, U) about -0.05: unrelated


def _provider(vecs_by_marker):
    # a text takes the vector of the FIRST marker it contains: list the more specific marker first
    class _P:
        def embed(self, texts):
            return [self._vec(t) for t in texts]

        def embed_single(self, text):
            return self._vec(text)

        def _vec(self, text):
            for marker, vec in vecs_by_marker.items():
                if marker in text:
                    return vec
            return [0.0]

    return _P()


OLD = "The gateway uses Postgres 14 on port 5433"
NEW = "The gateway migrated to Postgres Sixteen last week"
OTHER = "The invoice pipeline writes to S3 acme nightly"
MID = "Deploys of the gateway batch jobs run through Medium queue"
CLOSE = "Gateway Postgres Closeby replicas lag under load"


def _save(tmp_path, provider, saves):
    """Run saves through the real recall_save; return their replies."""
    from synapt.recall.server import recall_save

    replies = []
    with patch("synapt.recall.server.Path.cwd", return_value=tmp_path), \
         patch("synapt.recall.server.get_embedding_provider", return_value=provider), \
         patch("synapt.recall.server._invalidate_cache"):
        for kwargs in saves:
            replies.append(recall_save(**kwargs))
    return replies


def _rows(tmp_path):
    from synapt.recall.core import project_index_dir
    from synapt.recall.storage import RecallDB

    db = RecallDB(project_index_dir(tmp_path) / "recall.db")
    try:
        pending = db.list_pending_contradictions()
        statuses = {n["id"]: n.get("status") for n in db.load_knowledge_nodes("active")}
        return pending, statuses
    finally:
        db.close()


def test_N1_a_new_save_names_its_closest_earlier_node_and_the_flag_call_and_queues_nothing(tmp_path):
    prov = _provider({"Sixteen": VEC_B, "Postgres": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=NEW, category="fact", node_id="g2"),
    ])
    pending, active = _rows(tmp_path)
    assert pending == [], [dict(r) for r in pending]
    assert set(active) == {"g1", "g2"}, "the save must stay written and active"
    assert "Closest existing node: g1 (cos 0.95)" in replies[1], replies[1]
    assert "recall_contradict(action='flag', old_node_id='g1'" in replies[1], replies[1]


def test_N2_a_same_category_note_below_the_save_floor_is_not_named(tmp_path):
    """cos 0.50 clears the co-retrieval floor (0.40) and must NOT clear the save floor (0.60)."""
    prov = _provider({"Postgres": VEC_A, "Medium": VEC_M})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=MID, category="fact", node_id="m1"),
    ])
    assert "xisting node" not in replies[1], replies[1]
    assert "recall_contradict" not in replies[1], replies[1]


def test_N3_updating_an_existing_node_names_nothing(tmp_path):
    prov = _provider({"Sixteen": VEC_B, "Postgres": VEC_A})
    _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=NEW, category="fact", node_id="g2"),
    ])
    replies = _save(tmp_path, prov, [dict(content=NEW + " again", category="fact", node_id="g2")])
    assert "xisting node" not in replies[0], replies[0]


def test_N4_a_save_with_no_vector_says_the_check_was_skipped(tmp_path):
    replies = _save(tmp_path, None, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=NEW, category="fact", node_id="g2"),
    ])
    pending, active = _rows(tmp_path)
    assert pending == [] and set(active) == {"g1", "g2"}
    assert "Closest-node check skipped (no embedding)." in replies[1], replies[1]


def test_N5_a_failing_check_never_fails_the_save(tmp_path):
    prov = _provider({"Sixteen": VEC_B, "Postgres": VEC_A})
    with patch("synapt.recall.storage.RecallDB.get_knowledge_embeddings_by_ids",
               side_effect=RuntimeError("boom")):
        replies = _save(tmp_path, prov, [
            dict(content=OLD, category="fact", node_id="g1"),
            dict(content=NEW, category="fact", node_id="g2"),
        ])
    assert replies[1].startswith("Knowledge node saved: g2"), replies[1]
    assert "xisting node" not in replies[1], replies[1]
    _, active = _rows(tmp_path)
    assert set(active) == {"g1", "g2"}


def test_N6_the_same_pair_in_two_categories_names_nothing(tmp_path):
    prov = _provider({"Sixteen": VEC_B, "Postgres": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=NEW, category="decision", node_id="g2"),
    ])
    assert "xisting node" not in replies[1], replies[1]


def test_N7_with_two_candidates_the_closer_one_is_named(tmp_path):
    prov = _provider({"Sixteen": VEC_B, "Closeby": VEC_C, "Postgres": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=CLOSE, category="fact", node_id="c1"),
        dict(content=NEW, category="fact", node_id="g2"),
    ])
    # NEW is VEC_B: cos to g1 (VEC_A) about 0.95, to c1 (VEC_C) about 0.86; g1 is the closer
    assert "Closest existing node: g1 " in replies[2], replies[2]
    assert "c1" not in replies[2].split("Closest existing node:")[1].split(".")[0], replies[2]


def test_N8_a_near_restatement_of_an_existing_node_is_not_named(tmp_path):
    prov = _provider({"Postgres": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=OLD + " today", category="fact", node_id="g2"),
    ])
    assert "xisting node" not in replies[1], replies[1]


def test_N9_an_unrelated_new_save_names_nothing(tmp_path):
    prov = _provider({"Postgres": VEC_A, "invoice": VEC_U})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=OTHER, category="fact", node_id="i1"),
    ])
    assert "xisting node" not in replies[1], replies[1]


def test_N10_a_save_that_repeats_an_earlier_node_is_told_so_and_named(tmp_path):
    """The case of a copy: the same text under a new id. It names the earlier node and says how to change it,
    with or without a vector (the repeat needs no embedding)."""
    prov = _provider({"Postgres": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=OLD, category="fact", node_id="g1"),
        dict(content=OLD, category="fact", node_id="g2"),
    ])
    assert "Existing node g1 already says this" in replies[1], replies[1]
    assert "node_id='g1'" in replies[1], replies[1]
    pending, active = _rows(tmp_path)
    assert pending == [] and set(active) == {"g1", "g2"}, "nothing is queued and the save stands"
    (tmp_path / "second").mkdir()
    novec = _save(tmp_path / "second", None, [
        dict(content=OLD, category="fact", node_id="h1"),
        dict(content=OLD, category="fact", node_id="h2"),
    ])
    assert "Existing node h1 already says this" in novec[1], novec[1]


def test_N11_the_check_tokenizes_only_nodes_near_the_new_text(tmp_path):
    """The cost pin: with 30 unrelated nodes in the category, a new save must not tokenize them all.
    Scoring the cosine first and tokenizing only the nodes at or above the floor keeps the helper's cost
    down on a large category (measured 0.94 s per save on 4,966 nodes before this order)."""
    import synapt.recall.core as core

    prov = _provider({"Sixteen": VEC_B, "invoice": VEC_U, "Postgres": VEC_A})
    _save(tmp_path, prov, [dict(content=OLD, category="fact", node_id="g1")] + [
        dict(content=f"The invoice pipeline batch number {i} writes to S3 acme nightly", category="fact",
             node_id=f"far{i}")
        for i in range(30)
    ])
    real, calls = core._tokenize, []

    def counting(text):
        calls.append(text)
        return real(text)

    with patch("synapt.recall.core._tokenize", side_effect=counting):
        replies = _save(tmp_path, prov, [dict(content=NEW, category="fact", node_id="g2")])
    assert "Closest existing node: g1" in replies[0], replies[0]
    far = [t for t in calls if "invoice" in t]
    assert far == [], f"{len(far)} unrelated nodes were tokenized"


BASE19 = ("the gateway cluster uses postgres version fourteen on port five thousand four hundred "
          "thirty three for every production tenant")


def test_N12_with_a_vector_a_same_text_node_whose_stored_vector_is_far_is_not_named_a_repeat(tmp_path):
    """A stated edge of scoring the cosine first: a repeat (keyword overlap 0.9 or more) is only looked for
    among nodes whose vector is at or above the floor, or that have none. Real embedding models give
    near-identical text a near-identical vector; this pins the stub case, and that with no vector at all
    the same pair IS named."""
    prov = _provider({"betamark": VEC_U, "alphamark": VEC_A})
    replies = _save(tmp_path, prov, [
        dict(content=BASE19 + " betamark", category="fact", node_id="o1"),
        dict(content=BASE19 + " alphamark", category="fact", node_id="o2"),
    ])
    assert "xisting node" not in replies[1], replies[1]
    (tmp_path / "second").mkdir()
    novec = _save(tmp_path / "second", None, [
        dict(content=BASE19 + " betamark", category="fact", node_id="p1"),
        dict(content=BASE19 + " alphamark", category="fact", node_id="p2"),
    ])
    assert "Existing node p1 already says this" in novec[1], novec[1]
