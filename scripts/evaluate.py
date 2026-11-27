"""Reproducible retrieval evaluation (category-overlap relevance benchmark).

Protocol (fixed before any result was inspected):
  * 50 source contracts -> 25 development / 25 holdout query contracts (SPLIT_SEED).
  * The full corpus is indexed. Queries are category-annotated sentence groups whose
    first occurrence lies in the partition.
  * For each query, every group occurring only in the query's own source contract(s)
    and the query's own (exact normalized) group are ineligible results.
  * A result is relevant iff it shares >= 1 unfair-clause category with the query.
  * Primary metric nDCG@10, secondary Precision@5.

Usage:
    python scripts/evaluate.py --phase dev       # compare all methods, freeze selection
    python scripts/evaluate.py --phase holdout   # score frozen selection once
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.data import CATEGORIES, SentenceGroup  # noqa: E402
from app.models import ARTIFACTS_DIR, METHODS, embeddings_path, load_backend, load_corpus  # noqa: E402
from app.retrieval import DenseBackend, rank  # noqa: E402

SPLIT_SEED = 20261016  # chosen before running any retrieval experiment
K_NDCG, K_PREC = 10, 5
# Pre-registered selection rule thresholds ("section 4.4" of the experiment plan;
# see report/report.md, section 4).
MIN_GAIN = 0.02          # absolute dev nDCG@10 gain that counts as more than "minor"
MIN_CONSISTENCY = 0.60   # share of dev query contracts on which the challenger must win
RESULTS_DIR = ROOT / "results"
# Production gate ("section 8" of the experiment plan; see report/report.md), recorded 2026-10-16 after the dev run and dev probe,
# before the holdout was scored. CONTRACTS-BERT passed the numeric rule narrowly
# (+0.024 nDCG@10, 72% contract wins) but is ~80x slower (109 ms vs 1.4 ms median),
# adds a 441 MB model, and was the weakest method on the dev paraphrase probe
# (7 vs 10 BM25 / 12 MiniLM intended-category hits in top-5; compressed cosine scores).
# The gain was judged insufficient to justify size and latency; it stays an experiment.
PRODUCTION_GATE_REJECTED = {
    "contracts_bert": "Section 8 gate: +0.024 dev nDCG@10 does not justify ~80x latency, +441 MB model "
                      "and the weakest paraphrase-probe behaviour (dev-only decision, pre-holdout).",
}


# ---------------------------------------------------------------- metrics
def dcg(rels: list[int]) -> float:
    return float(sum(r / np.log2(i + 2) for i, r in enumerate(rels)))


def ndcg_at_k(rels: list[int], n_relevant: int, k: int = K_NDCG) -> float:
    """Binary-relevance nDCG@k; the ideal ranking has min(n_relevant, k) hits."""
    ideal = dcg([1] * min(n_relevant, k))
    return dcg(rels[:k]) / ideal if ideal > 0 else 0.0


def precision_at_k(rels: list[int], k: int = K_PREC) -> float:
    return sum(rels[:k]) / k


# ---------------------------------------------------------------- protocol
def split_contracts(contracts: list[str], seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    perm = np.random.default_rng(seed).permutation(sorted(contracts))
    half = len(perm) // 2
    return {"dev": sorted(perm[:half].tolist()), "holdout": sorted(perm[half:].tolist())}


def build_queries(groups: list[SentenceGroup], partition: set[str]) -> list[int]:
    return [i for i, g in enumerate(groups) if g.categories and g.occurrences[0].contract in partition]


def eligibility(groups: list[SentenceGroup], query_idx: int) -> np.ndarray:
    excluded = groups[query_idx].contracts
    mask = np.array([bool(g.contracts - excluded) for g in groups])
    mask[query_idx] = False
    return mask


def evaluate_method(backend, groups: list[SentenceGroup], queries: list[int]) -> list[dict]:
    cat_sets = [set(g.categories) for g in groups]
    # For dense backends, query sentences are corpus groups: reuse their stored embeddings.
    rows = []
    for qi in queries:
        if isinstance(backend, DenseBackend):
            scores = backend.embeddings @ backend.embeddings[qi]
        else:
            scores = backend.scores(groups[qi].text)
        eligible = eligibility(groups, qi)
        qcats = cat_sets[qi]
        n_rel = sum(1 for j in np.flatnonzero(eligible) if cat_sets[j] & qcats)
        top = rank(scores, K_NDCG, eligible)
        rels = [int(bool(cat_sets[j] & qcats)) for j in top]
        rows.append({
            "query_idx": int(qi),
            "query_id": groups[qi].group_id,
            "contract": groups[qi].occurrences[0].contract,
            "categories": sorted(qcats),
            "n_relevant": n_rel,
            "ndcg@10": ndcg_at_k(rels, n_rel),
            "p@5": precision_at_k(rels),
            "top": [int(j) for j in top],
            "rels": rels,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    by_cat, by_contract = defaultdict(list), defaultdict(list)
    for r in rows:
        for c in r["categories"]:
            by_cat[c].append(r["ndcg@10"])
        by_contract[r["contract"]].append(r["ndcg@10"])
    return {
        "n_queries": len(rows),
        "ndcg@10": float(np.mean([r["ndcg@10"] for r in rows])),
        "p@5": float(np.mean([r["p@5"] for r in rows])),
        "ndcg@10_by_category": {c: {"n": len(by_cat[c]), "ndcg@10": float(np.mean(by_cat[c]))}
                                for c in CATEGORIES if by_cat[c]},
        "ndcg@10_by_contract": {c: float(np.mean(v)) for c, v in sorted(by_contract.items())},
    }


def compare(rows_a: list[dict], rows_b: list[dict], summary_a: dict, summary_b: dict) -> dict:
    """Challenger a vs reference b: mean gain, per-query W/T/L and per-contract consistency."""
    diffs = np.array([a["ndcg@10"] - b["ndcg@10"] for a, b in zip(rows_a, rows_b)])
    ca, cb = summary_a["ndcg@10_by_contract"], summary_b["ndcg@10_by_contract"]
    contract_wins = sum(ca[c] > cb[c] for c in ca)
    return {
        "ndcg@10_gain": float(summary_a["ndcg@10"] - summary_b["ndcg@10"]),
        "query_wins": int((diffs > 1e-9).sum()),
        "query_ties": int((np.abs(diffs) <= 1e-9).sum()),
        "query_losses": int((diffs < -1e-9).sum()),
        "contract_win_share": contract_wins / len(ca),
    }


def select(summaries: dict, comparisons: dict) -> tuple[str, list[str]]:
    """Pre-registered rule: start from BM25 (simplest); move to a more complex method only
    if it beats the current choice by >= MIN_GAIN nDCG@10 on >= MIN_CONSISTENCY of contracts."""
    current, log = "bm25", []
    for challenger in ["minilm", "contracts_bert"]:
        if challenger not in summaries:
            continue
        cmp = comparisons[f"{challenger}_vs_{current}"]
        ok = cmp["ndcg@10_gain"] >= MIN_GAIN and cmp["contract_win_share"] >= MIN_CONSISTENCY
        log.append(f"{challenger} vs {current}: gain={cmp['ndcg@10_gain']:+.4f}, "
                   f"contract win share={cmp['contract_win_share']:.2f} -> {'switch' if ok else 'keep ' + current}")
        if ok:
            current = challenger
    return current, log


def measure_cost(backend, groups: list[SentenceGroup], queries: list[int], method: str, n: int = 200) -> dict:
    sample = [groups[i].text for i in queries[:n]]
    for q in sample[:5]:
        backend.scores(q)  # warm-up
    times = []
    for q in sample:
        t0 = time.perf_counter()
        rank(backend.scores(q), K_NDCG)
        times.append((time.perf_counter() - t0) * 1000)
    cost = {"latency_ms_median": float(np.median(times)), "latency_ms_p95": float(np.percentile(times, 95))}
    if method != "bm25":
        model_dir = ARTIFACTS_DIR / "models" / method
        cost["model_mb"] = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()) / 1e6
        cost["index_mb"] = embeddings_path(method).stat().st_size / 1e6
        cost["n_parameters_m"] = sum(p.numel() for p in backend.encoder.model.parameters()) / 1e6
    else:
        cost["model_mb"] = 0.0
        cost["index_mb"] = backend.matrix.data.nbytes / 1e6
        cost["n_parameters_m"] = 0.0
    return cost


def write_per_query(path: Path, groups: list[SentenceGroup], per_method: dict[str, list[dict]]) -> None:
    methods = list(per_method)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "contract", "categories", "n_relevant", "query",
                    *[f"{m}_ndcg@10" for m in methods], *[f"{m}_p@5" for m in methods]])
        for i in range(len(per_method[methods[0]])):
            r0 = per_method[methods[0]][i]
            w.writerow([r0["query_id"], r0["contract"], "|".join(r0["categories"]), r0["n_relevant"],
                        groups[r0["query_idx"]].text,
                        *[f"{per_method[m][i]['ndcg@10']:.4f}" for m in methods],
                        *[f"{per_method[m][i]['p@5']:.2f}" for m in methods]])


def failure_examples(groups: list[SentenceGroup], per_method: dict[str, list[dict]], n: int = 4) -> dict:
    """Queries with zero relevant hits in the top 5, plus the biggest dense-vs-BM25 swings."""
    out = {}
    def show(r):
        return {"query": groups[r["query_idx"]].text, "categories": r["categories"],
                "ndcg@10": round(r["ndcg@10"], 3),
                "top3": [{"text": groups[j].text, "categories": groups[j].categories} for j in r["top"][:3]]}
    for m, rows in per_method.items():
        zeros = [r for r in rows if r["p@5"] == 0]
        out[f"{m}_zero_p@5"] = {"count": len(zeros), "examples": [show(r) for r in zeros[:n]]}
    if "bm25" in per_method:
        for m in per_method:
            if m == "bm25":
                continue
            pairs = sorted(zip(per_method[m], per_method["bm25"]), key=lambda p: p[0]["ndcg@10"] - p[1]["ndcg@10"])
            out[f"{m}_worst_vs_bm25"] = [{"dense": show(a), "bm25": show(b)} for a, b in pairs[:2]]
            out[f"{m}_best_vs_bm25"] = [{"dense": show(a), "bm25": show(b)} for a, b in pairs[-2:]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dev", "holdout"], required=True)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--force", action="store_true", help="re-run holdout (breaks the run-once rule)")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    groups = load_corpus()
    contracts = sorted({o.contract for g in groups for o in g.occurrences})
    split = split_contracts(contracts)
    partition = set(split[args.phase])
    queries = build_queries(groups, partition)
    query_cats = defaultdict(int)
    for qi in queries:
        for c in groups[qi].categories:
            query_cats[c] += 1
    missing = [c for c in CATEGORIES if not query_cats[c]]
    print(f"{args.phase}: {len(partition)} contracts, {len(queries)} queries, per-category {dict(query_cats)}")
    if missing:
        print(f"WARNING: categories without {args.phase} queries: {missing}")

    selection_path = ARTIFACTS_DIR / "selection.json"
    if args.phase == "holdout":
        if not selection_path.exists():
            sys.exit("Run --phase dev first: the selection must be frozen before the holdout is scored.")
        if (RESULTS_DIR / "holdout.json").exists() and not args.force:
            sys.exit("Holdout already scored once; refusing to re-run (use --force to override).")

    methods = args.methods.split(",")
    per_method, summaries, costs = {}, {}, {}
    for m in methods:
        backend = load_backend(m, groups)
        t0 = time.perf_counter()
        per_method[m] = evaluate_method(backend, groups, queries)
        summaries[m] = summarize(per_method[m])
        costs[m] = measure_cost(backend, groups, queries, m)
        print(f"{m:15s} nDCG@10={summaries[m]['ndcg@10']:.4f}  P@5={summaries[m]['p@5']:.4f}  "
              f"({time.perf_counter() - t0:.0f}s, median latency {costs[m]['latency_ms_median']:.1f} ms)")
        del backend

    comparisons = {}
    for a in methods:
        for b in methods:
            if a != b:
                comparisons[f"{a}_vs_{b}"] = compare(per_method[a], per_method[b], summaries[a], summaries[b])

    report = {
        "phase": args.phase,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_seed": SPLIT_SEED,
        "contracts": split[args.phase],
        "query_categories": dict(query_cats),
        "summaries": summaries,
        "comparisons": comparisons,
        "costs": costs,
        "failures": failure_examples(groups, per_method),
    }

    if args.phase == "dev":
        rule_result, rule_log = select(summaries, comparisons)
        gated = {m: s for m, s in summaries.items() if m not in PRODUCTION_GATE_REJECTED}
        selected, _ = select(gated, comparisons)
        for line in rule_log:
            print(line)
        print(f"numeric rule result: {rule_result}; SELECTED after section 8 gate: {selected}")
        selection = {
            "selected": selected,
            "numeric_rule_result": rule_result,
            "production_gate_rejected": {m: r for m, r in PRODUCTION_GATE_REJECTED.items() if m in summaries},
            "frozen_at": report["run_at"],
            "rule": f"start at bm25; switch to a more complex method only if dev nDCG@10 gain >= {MIN_GAIN} "
                    f"and it wins on >= {MIN_CONSISTENCY:.0%} of dev query contracts; then apply the plan "
                    f"section 8 production gate",
            "rule_log": rule_log,
            "split_seed": SPLIT_SEED,
            "dev_ndcg@10": {m: summaries[m]["ndcg@10"] for m in methods},
        }
        selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        report["selection"] = selection
    else:
        report["selection"] = json.loads(selection_path.read_text(encoding="utf-8"))

    (RESULTS_DIR / f"{args.phase}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_per_query(RESULTS_DIR / f"{args.phase}_per_query.csv", groups, per_method)


if __name__ == "__main__":
    main()
