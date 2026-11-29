# CLAIR — Clause Intelligence and Retrieval

[![CI](https://github.com/mvprm/clair/actions/workflows/ci.yml/badge.svg)](https://github.com/mvprm/clair/actions/workflows/ci.yml)
[![Live demo on Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/mvprm/clair)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

CLAIR searches Terms-of-Service clauses. Describe a clause in your own words, and CLAIR finds the sentences in
**50 real Terms of Service** (9,414 sentences, CLAUDETTE corpus) that say something similar. Every result shows
which contract it came from. An optional classifier flags clauses as *potentially unfair*.

The project is built as an evidence-driven retrieval study packaged as a production-style service:
three retrieval backends were benchmarked on contract-disjoint splits, and the serving backend was chosen
with a **pre-registered selection rule** before the held-out data was scored.
No generative LLMs and no RAG are used.

**Try it live:** <https://huggingface.co/spaces/mvprm/clair> (free hardware; the first request after the Space has been idle may take up to a minute).

<p align="center">
  <img src="docs/images/search_and_classify.png" alt="CLAIR web UI: a termination clause is flagged as potentially unfair and the five most similar clauses from real Terms of Service are listed with their source contracts" width="780">
</p>

## Highlights

- **Search with sources.** Every hit links back to its contract and sentence position. Sentences that appear word-for-word in several contracts are shown once, with all their sources.
- **Three backends compared.** BM25, `all-MiniLM-L6-v2` and CONTRACTS-BERT (`nlpaueb/bert-base-uncased-contracts`), with model revisions pinned to commit SHAs.
- **Rigorous evaluation.**
  - 25/25 contract-disjoint development/holdout split with a fixed seed.
  - nDCG@10 and P@5, broken down by category and by contract.
  - Results from the query's own contract are excluded.
  - A guard stops the holdout from being scored twice.
  - 15 paraphrase-probe queries were written before any result was seen.
- **Engineering trade-offs on the record.** CONTRACTS-BERT narrowly passed the numeric rule, but a production gate rejected it: about 80× latency and a 441 MB model for +0.024 nDCG@10. On the holdout, its margin fell below the rule's threshold.
- **Production packaging.**
  - One Docker image (python:3.12-slim) that runs as a non-root user and checks `/ready` for its health check.
  - The index is built when the image is built, and nothing is downloaded at runtime.
  - Requests are validated.
  - 23 unit and API tests, which can also run against the live container.

## Results

**Retrieval** (category-overlap benchmark; 497 dev / 519 holdout queries)

| Method | Dev nDCG@10 | Holdout nDCG@10 | Holdout P@5 | Median / p95 latency | Model + index |
|---|---|---|---|---|---|
| **BM25 (served)** | 0.603 | 0.619 | 0.632 | 1.4 / 1.9 ms | 0 + 1.7 MB |
| MiniLM | 0.486 | 0.522 | 0.544 | 22 / 48 ms | 92 + 14 MB |
| CONTRACTS-BERT | 0.627 | 0.635 | 0.654 | 109 / 287 ms | 441 + 28 MB |

On the paraphrase probe, the ranking reversed. MiniLM handled everyday wording best (12 intended-category hits in the top 5), followed by BM25 (10) and CONTRACTS-BERT (7). No method handles negation.

**Unfair-clause classifier** (TF-IDF + logistic regression; held-out contracts, n = 2,351)

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| TF-IDF + LR (threshold 0.42) | 0.634 | 0.780 | **0.700** | **0.766** |
| Always-negative baseline | 0.000 | 0.000 | 0.000 | 0.085 |

The full method, experiments, ablations and limitations are in the **[technical report](report/report.md)**
([Word version](CLAIR_Technical_Report.docx)). A file-by-file code walkthrough is in
**[docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md)**.

![nDCG@10 per category, development and holdout](report/figures/ndcg_by_category.png)

## Architecture

```text
                  build time (scripts/build_index.py)                    runtime (app/)
data/ToS ──► validate & align labels ──► normalize ──► group duplicates ──► corpus.json
                                                                              │
             evaluate.py (dev) ──► selection.json (frozen backend) ───────────┤
             train_classifier.py ──► classifier.joblib ───────────────────────┤
                                                                              ▼
                                         FastAPI ── /search  ──► BM25 | dense backend ──► ranked hits + provenance
                                                 ── /classify ──► TF-IDF + LR ──► probability vs tuned threshold
                                                 ── /ready, /health, / (static UI)
```

## Deployment (Hugging Face Spaces)

The live demo runs this repository's Docker image on a Hugging Face Docker Space.
After CI passes on `main`, [`deploy-space.yml`](.github/workflows/deploy-space.yml) copies only the files the image needs
(the app, the index build script, the frozen artifacts and the CLAUDETTE sentence and label files) together with
[`space/README.md`](space/README.md), which holds the Space configuration, and uploads them to the Space.
Setup: create a Hugging Face write token and save it as the repository secret `HF_TOKEN`.

## Quick start (Docker)

```bash
docker build -t clair .
docker run --rm -p 8000:8000 clair
```

Open <http://localhost:8000> for the UI and <http://localhost:8000/docs> for the interactive OpenAPI docs.
The image builds the index for the selected backend at build time, then runs with `HF_HUB_OFFLINE=1`.

Smoke-test the running container:

```bash
API_URL=http://localhost:8000 python -m pytest tests/test_api.py -q
```

## Screenshots

| A fair clause: not flagged, related clauses still retrieved | Interactive API documentation |
|---|---|
| <img src="docs/images/fair_clause.png" alt="A user-friendly account-deletion clause classified as not potentially unfair, with similar clauses listed" width="420"> | <img src="docs/images/openapi_docs.png" alt="Swagger UI listing the health, ready, search and classify endpoints" width="420"> |

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/search` | `{"query": "...", "k": 10}` → ranked hits: `rank`, `group_id`, `text`, `score`, `method`, `occurrences[]` (`contract`, `position`, `original`) |
| `POST` | `/classify` | `{"text": "..."}` → `potentially_unfair`, `probability`, `threshold` (503 if the classifier artifact is missing) |
| `GET` | `/health` | liveness |
| `GET` | `/ready` | readiness: backend loaded, corpus size, classifier availability |
| `GET` | `/` | web UI |

Validation: a blank or missing query, a query over 2,000 characters, or a `k` outside the integers 1–50 returns `422`.
Scores are BM25 or cosine scores. They order results within one method and are **not probabilities**.

```bash
curl -s -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"query": "We may suspend or terminate your account at any time without notice.", "k": 3}'
```

```json
{
  "query": "We may suspend or terminate your account at any time without notice.",
  "method": "bm25",
  "k": 3,
  "results": [
    {
      "rank": 1,
      "text": "onavo may terminate this agreement, or terminate or suspend your access to any of the services at any time, with or without cause, with or without notice.",
      "score": 28.893,
      "occurrences": [{"contract": "Onavo", "position": 66, "original": "..."}]
    }
  ]
}
```

(The response is abridged.)

## Repository layout

```text
app/
  main.py          FastAPI routes, validation, static UI
  data.py          corpus loading, alignment checks, normalization, duplicate grouping
  retrieval.py     BM25 + dense (mean-pooled transformer) backends, shared ranking/formatting
  models.py        pinned model registry, artifact loading, selected backend
  static/          web UI (plain HTML/CSS/JS, no build step)
scripts/
  build_index.py       persist corpus/manifest, download pinned models, embed corpus
  evaluate.py          category-overlap retrieval benchmark (dev / holdout) + frozen selection
  probe.py             hand-written paraphrase probe (top-5 per method)
  probe_queries.json   probe queries (written before any result was seen)
  train_classifier.py  optional classifier: TF-IDF + logistic regression
notebooks/exploration.ipynb   exploratory data analysis
report/            technical report (Markdown) and figures
docs/              technical guide and screenshots
tests/             unit + API smoke tests (in-process or against a live URL)
artifacts/         selection.json, classifier.joblib, manifest (indexes/models are rebuilt)
results/           evaluation outputs (json/csv/md)
data/ToS/          CLAUDETTE corpus
```

## Reproducing the experiments

Requires Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt   # Linux/macOS: .venv/bin/pip
```

Then, in order:

```bash
python scripts/build_index.py              # validate corpus, download pinned models, embed (~3 min MiniLM, ~15 min CONTRACTS-BERT on CPU)
python scripts/evaluate.py --phase dev     # compare methods on 25 dev contracts, freeze artifacts/selection.json
python scripts/probe.py --subset dev       # paraphrase probe, dev queries
python scripts/evaluate.py --phase holdout # score the frozen selection once (pass --force to re-run)
python scripts/probe.py --subset final     # untouched probe queries
python scripts/train_classifier.py         # contract-disjoint 30/10/10 split
python -m pytest -q
```

Seeds are fixed in code (`SPLIT_SEED`, `CLF_SPLIT_SEED`). In `selection.json` and `results/*.json`, "section 4.4"
and "section 8 gate" refer to the selection rule and production gate described in
[report §4](report/report.md#4-methodology-design-decisions).

To run the API locally without Docker, build the selected backend's index first:

```bash
python scripts/build_index.py --methods selected
uvicorn app.main:app --port 8000
```

`SEARCH_METHOD=bm25|minilm|contracts_bert` overrides the selected backend for experiments; that backend's index must already be built.

## Limitations

- Category overlap measures *topical* similarity of annotated clauses, not legal equivalence.
- BM25 is weak on vocabulary mismatch, and no method models negation or conditions.
- The classifier predicts CLAUDETTE annotations; **it is not legal advice or a legal determination.**
- Search is exact and in-memory, which suits about 10k sentences, not millions.
- `artifacts/classifier.joblib` is a pickle. Load it only from this repository, with the pinned scikit-learn version.

See [report §8](report/report.md#8-trade-offs-and-limitations) for the full discussion and next steps,
including a hybrid BM25 + MiniLM ranking.

## Data and acknowledgements

The corpus is **CLAUDETTE**. Its 50 Terms of Service were annotated for potentially unfair clauses, and it is
redistributed here unmodified for research and demonstration purposes. If you use the data, please cite:

> M. Lippi, P. Pałka, G. Contissa, F. Lagioia, H.-W. Micklitz, G. Sartor, P. Torroni.
> *CLAUDETTE: an Automated Detector of Potentially Unfair Clauses in Online Terms of Service.*
> Artificial Intelligence and Law, 2019. [arXiv:1805.01217](https://arxiv.org/abs/1805.01217)

The pretrained models are [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
and [nlpaueb/bert-base-uncased-contracts](https://huggingface.co/nlpaueb/bert-base-uncased-contracts).

## License

The code is released under the [MIT License](LICENSE). The CLAUDETTE data and the pretrained models remain under their
original terms.
