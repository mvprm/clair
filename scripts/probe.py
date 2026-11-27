"""Qualitative paraphrase probe: top-5 results per method for hand-written queries.

Usage:
    python scripts/probe.py --subset dev     # development diagnostics
    python scripts/probe.py --subset final   # untouched queries, run after the holdout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.models import METHODS, load_backend, load_corpus  # noqa: E402
from app.retrieval import rank  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["dev", "final"], required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    spec = json.loads((ROOT / "scripts" / "probe_queries.json").read_text(encoding="utf-8"))
    queries = [q for q in spec["queries"] if q["subset"] == args.subset]
    groups = load_corpus()

    results = {q["id"]: {"query": q, "results": {}} for q in queries}
    for method in METHODS:
        backend = load_backend(method, groups)
        for q in queries:
            scores = backend.scores(q["query"])
            results[q["id"]]["results"][method] = [
                {"text": groups[i].text, "categories": groups[i].categories,
                 "contracts": sorted(groups[i].contracts), "score": round(float(scores[i]), 4)}
                for i in rank(scores, args.k)
            ]
        del backend

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"probe_{args.subset}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [f"# Probe results ({args.subset})", ""]
    for qid, r in results.items():
        q = r["query"]
        lines += [f"## {qid} [{q['type']}; intended: {q['intent']}]", f"> {q['query']}", ""]
        for method, hits in r["results"].items():
            lines.append(f"**{method}**")
            for n, h in enumerate(hits, 1):
                cats = ",".join(h["categories"]) or "-"
                lines.append(f"{n}. [{cats}] ({h['score']}) {h['text']}")
            lines.append("")
    (out_dir / f"probe_{args.subset}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
