"""Correctness tests for data handling, ranking, evaluation protocol and metrics."""

from pathlib import Path

import numpy as np
import pytest

from app.data import Occurrence, group_duplicates, load_occurrences, normalize
from app.models import ARTIFACTS_DIR, embeddings_path, load_backend, load_corpus
from app.retrieval import BM25Backend, format_results, rank
from scripts.evaluate import eligibility, ndcg_at_k, precision_at_k, split_contracts

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "ToS"


# ---------------------------------------------------------------- data
def test_corpus_label_alignment():
    occ = load_occurrences(DATA_DIR)
    assert len(occ) == 9414
    assert len({o.contract for o in occ}) == 50
    # binary flag and category labels agree on every sentence
    assert all(o.unfair == bool(o.categories) for o in occ)


def test_misaligned_labels_rejected(tmp_path):
    for sub in ["Sentences", "Labels", *(f"Labels_{c}" for c in ["A", "CH", "CR", "J", "LAW", "LTD", "TER", "USE"])]:
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "x.txt").write_text("a\nb\n" if sub == "Sentences" else "-1\n-1\n", encoding="utf-8")
    (tmp_path / "Labels" / "x.txt").write_text("-1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="rows"):
        load_occurrences(tmp_path)


def test_normalize_ptb_and_negation():
    assert normalize("we do n't -lrb- ever -rrb- share `` data '' .") == 'we don\'t (ever) share " data ".'
    assert "not" in normalize("You may NOT  use the service .")


def test_duplicate_grouping_keeps_provenance_and_logs_conflicts():
    occ = [
        Occurrence("A", 0, "we may terminate .", True, ["TER"]),
        Occurrence("B", 3, "We may terminate .", False, []),
        Occurrence("B", 4, "other sentence .", False, []),
    ]
    groups, conflicts = group_duplicates(occ)
    assert len(groups) == 2
    g = groups[0]
    assert [(o.contract, o.position) for o in g.occurrences] == [("A", 0), ("B", 3)]
    assert g.categories == ["TER"] and g.unfair
    assert len(conflicts) == 1 and conflicts[0]["group_id"] == g.group_id


# ---------------------------------------------------------------- ranking
def test_rank_is_stable_and_respects_eligibility():
    scores = np.array([0.5, 0.9, 0.5, 0.9, 0.1])
    assert rank(scores, 5).tolist() == [1, 3, 0, 2, 4]
    eligible = np.array([True, False, True, True, False])
    assert rank(scores, 5, eligible).tolist() == [3, 0, 2]


def test_bm25_prefers_matching_terms():
    bm25 = BM25Backend(["we may terminate your account", "governing law is england", "account settings page"])
    assert rank(bm25.scores("terminate account"), 1).tolist() == [0]
    assert bm25.scores("zzz unknown").max() == 0


def test_eligibility_excludes_self_and_own_contract():
    occ = [
        Occurrence("A", 0, "q", True, ["TER"]),
        Occurrence("A", 1, "same contract", True, ["TER"]),
        Occurrence("B", 0, "other contract", True, ["TER"]),
        Occurrence("A", 2, "shared", False, []),
        Occurrence("C", 0, "shared", False, []),
    ]
    groups, _ = group_duplicates(occ)
    assert eligibility(groups, 0).tolist() == [False, False, True, True]


# ---------------------------------------------------------------- metrics
def test_metrics_on_controlled_example():
    assert ndcg_at_k([1, 1, 0], n_relevant=2) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 1], n_relevant=2) == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)))
    assert ndcg_at_k([0, 0], n_relevant=0) == 0.0
    assert precision_at_k([1, 0, 1, 0, 0, 1]) == pytest.approx(0.4)


def test_split_is_deterministic_and_disjoint():
    contracts = [f"c{i}" for i in range(50)]
    s1, s2 = split_contracts(contracts), split_contracts(contracts)
    assert s1 == s2
    assert len(s1["dev"]) == len(s1["holdout"]) == 25
    assert not set(s1["dev"]) & set(s1["holdout"])


# ---------------------------------------------------------------- output format
@pytest.mark.skipif(not embeddings_path("minilm").exists(), reason="MiniLM index not built")
def test_bm25_and_minilm_share_output_format():
    groups = load_corpus(ARTIFACTS_DIR)
    query = "we may terminate your account at any time"
    keys = None
    for method in ["bm25", "minilm"]:
        backend = load_backend(method, groups)
        scores = backend.scores(query)
        hits = format_results(groups, scores, rank(scores, 5), backend.method)
        assert [h["rank"] for h in hits] == [1, 2, 3, 4, 5]
        assert all(h["method"] == method for h in hits)
        assert [h["score"] for h in hits] == sorted([h["score"] for h in hits], reverse=True)
        shape = [sorted(h) for h in hits] + [sorted(hits[0]["occurrences"][0])]
        keys = keys or shape
        assert shape == keys
