# CLAIR — Clause Intelligence and Retrieval: Technical Report

## 1. Summary

CLAIR (Clause Intelligence and Retrieval) is a containerized FastAPI service that indexes the 9,414 sentences of the CLAUDETTE Terms-of-Service corpus (50 contracts) and returns the most similar sentences to a free-text query, with provenance. We compared three retrieval methods on an automated category-overlap benchmark: **BM25** (lexical), **all-MiniLM-L6-v2** (general sentence encoder) and **CONTRACTS-BERT** (contract-domain BERT, mean-pooled). We also ran a hand-written paraphrase probe. We optionally trained a **TF-IDF + logistic-regression** classifier for the "potentially unfair" label.

- **Retrieval benchmark (holdout, 519 queries):** nDCG@10 was BM25 0.619, MiniLM 0.522 and CONTRACTS-BERT 0.635.
- **Paraphrase probe:** the ranking reversed. MiniLM handled user-style paraphrases best and CONTRACTS-BERT worst.
- **Selected backend: BM25.** It was frozen on development data before the holdout was scored. CONTRACTS-BERT passed the numeric selection rule narrowly (+0.024 dev nDCG@10). The pre-registered production gate rejected it because the gain does not justify ~80× latency and a 441 MB model, and its paraphrase behaviour was weakest. On the holdout its margin shrank to +0.016, below the switching threshold.
- **Classifier (held-out contracts):** F1 0.70, PR-AUC 0.77, recall 0.78. The always-negative baseline scores F1 0 and PR-AUC 0.085, despite 91.5% accuracy.
- **Delivery:** one Docker image (412 MB) with no runtime downloads. HTTP smoke tests pass against the running container. A minimal web UI is included.

No generative model or RAG is used anywhere.

## 2. Objectives

1. Index the corpus with conservative preprocessing and keep where every sentence came from (provenance).
2. Answer the research question: *does a pretrained sentence encoder retrieve functionally or topically related ToS sentences better than a strong lexical baseline?* Secondary question: *how do the methods behave on paraphrases, negation and conditions?*
3. Choose the production backend from development evidence only, then evaluate it once on held-out contracts.
4. Expose `/search`, `/health`, `/ready` (and `/classify`) over REST, ship them in a Docker container, and add a minimal UI.
5. Extensions: a binary unfair-clause classifier, and a contract-domain embedding experiment (CONTRACTS-BERT).

## 3. Exploratory data analysis

- **Integrity:** all 50 contracts have line-aligned sentence, binary-label and 8 category-label files, and every label is in {1, −1}. The binary flag equals "has any category" for every sentence. Contracts range from 60 to 548 sentences (median 153).
- **Imbalance:** 1,032 sentences (11.0%) are potentially unfair. The categories are uneven: LTD 296, TER 236, CH 188, CR 118, USE 117, LAW 70, J 68, A 44. 95 sentences carry more than one category, mostly TER together with CR or CH.
- **Duplicates:** normalized text collapses 9,414 sentences into 9,232 groups. 107 groups appear in more than one contract, usually boilerplate shared by related companies (e.g. Instagram/Oculus/Onavo). One group has conflicting annotations: Facebook labels it TER and Instagram labels it fair.
- **Text artifacts:** the text is lowercased Penn-Treebank output. 2,374 sentences contain bracket or quote tokens such as `-lrb-`. Sentence-splitting errors exist, e.g. "9gag." / "com (the site)…", plus 8 fragments of three tokens or fewer.
- **Lexical signal:** on cross-contract pairs, same-category sentences share more vocabulary than different-category ones (mean Jaccard 0.138 vs 0.100). Overlap is highest for J, LAW, USE and A (0.18–0.20) and lowest for LTD and CH (0.13). This predicts BM25 will be strong on jurisdiction and governing-law clauses.

![Annotated sentences per unfair-clause category](figures/category_counts.png)

## 4. Methodology (design decisions)

**Preprocessing.** We map PTB tokens back to brackets and quotes, rejoin contractions (`do n't` → `don't`), fix punctuation spacing and collapse whitespace. Normalization is deliberately conservative: no stemming and no stop-word removal, so negations and qualifiers survive. The same function is applied to queries. Exact normalized duplicates are grouped under a stable ID (a SHA-1 of the text), and every occurrence keeps its contract, position and original string. Labels are kept as metadata and are **never used as ranking features**. A manifest records the input fingerprint, preprocessing version, model revisions, selected backend and split seed.

**Retrieval backends.** All three use exact search (no ANN), because ~9k vectors need none.
- **BM25:** Okapi BM25 (k1 = 1.5, b = 0.75, non-negative IDF), scored with a sparse matrix product.
- **MiniLM:** `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision. Mean pooling over the attention mask plus L2 normalization, verified identical to the sentence-transformers reference (max difference 7e-8). Cosine similarity is computed as a dot product.
- **CONTRACTS-BERT:** `nlpaueb/bert-base-uncased-contracts` at a pinned revision, with the same pooling code. The token limit is 256 for both dense models; only 2 sentences exceed 256 word tokens.
- **Shared ranking:** every backend returns a score vector and shares one ranking and formatting function. Ties are broken deterministically by index.

**Relevance benchmark.** The 50 contracts are split 25 / 25 into development and holdout *query* contracts, with a seed fixed before any experiment; the full corpus stays indexed.
- **Queries:** every category-annotated group whose first occurrence lies in the partition, giving 497 dev and 519 holdout queries. All 8 categories are represented in both.
- **Exclusions:** results from the query's own contract(s) and the query's own group are ineligible, identically for every method.
- **Relevance:** a result is relevant if it shares at least one category with the query.
- **Metrics:** nDCG@10 (primary) and Precision@5, with breakdowns per category and per contract, plus per-query win/tie/loss counts. We make no significance claims, because sentences within a contract are not independent.

**Pre-registered selection rule.** Start from BM25, the simplest method. Switch to a more complex method only if it gains at least 0.02 dev nDCG@10 **and** wins on at least 60% of dev query contracts. CONTRACTS-BERT must additionally pass a production gate: its quality gain must justify its size and latency, judged on dev evidence including the paraphrase probe. (In `artifacts/selection.json`, `results/*.json` and `scripts/evaluate.py`, "section 4.4" refers to this selection rule and "section 8 gate" to this production gate, as numbered in the original experiment plan.)

**Paraphrase probe.** We wrote 15 queries before seeing any results: paraphrases, vocabulary substitutions, 4 negation/condition cases and 1 off-category query. Queries P01–P10 are development queries; P11–P15 were kept untouched until after the holdout run. By design there are no numeric 0/1/2 ratings. We report the intended-category hits in the top 5 and qualitative observations.

**Classifier (optional extension).** A separate contract-disjoint 30/10/10 split with its own seed. Duplicates are collapsed within each partition, and dev/test sentences that also appear in an earlier partition are purged (14 from dev, 54 from test). Word 1–2-gram TF-IDF is fitted on training contracts only, followed by logistic regression with `class_weight="balanced"`. C is chosen from {0.01…100} on dev PR-AUC, and the threshold is the dev F1-maximising one. Test is scored once.

## 5. Experiments

The experiments ran in this order. Every run is reproducible from `scripts/`.

- **E1 – Index build:** corpus validation and grouping, then MiniLM and CONTRACTS-BERT embeddings. Sorting texts by length before batching (to minimise padding) brought CPU encoding to ~3 minutes for MiniLM and ~14 minutes for CONTRACTS-BERT.
- **E2 – Dev comparison** of the three methods on 497 queries, followed by the selection rule.
- **E3 – Dev paraphrase probe** (P01–P10), inspected before the decision was finalised.
- **E4 – Production gate** applied and the selection frozen (`artifacts/selection.json`, recording both the numeric rule result and the gate decision).
- **E5 – Holdout run, once** (519 queries; the script refuses a second run), then the untouched probe subset (P11–P15).
- **E6 – Classifier** training, model selection on dev, and a single test evaluation.

## 6. Results and interpretation

**Retrieval benchmark.**

| Method | Dev nDCG@10 | Dev P@5 | Holdout nDCG@10 | Holdout P@5 | Median / p95 latency | Model + index |
|---|---|---|---|---|---|---|
| BM25 | 0.603 | 0.619 | 0.619 | 0.632 | 1.4 / 1.9 ms | 0 + 1.7 MB |
| MiniLM | 0.486 | 0.508 | 0.522 | 0.544 | 22 / 48 ms | 92 + 14 MB |
| CONTRACTS-BERT | 0.627 | 0.652 | 0.635 | 0.654 | 109 / 287 ms | 441 + 28 MB |

| Comparison | Phase | Δ nDCG@10 | Query W / T / L | Contracts won |
|---|---|---|---|---|
| MiniLM vs BM25 | dev | −0.117 | 136 / 38 / 323 | 4% |
| CONTRACTS-BERT vs BM25 | dev | +0.024 | 235 / 72 / 190 | 72% |
| MiniLM vs BM25 | holdout | −0.097 | 160 / 34 / 325 | 0% |
| CONTRACTS-BERT vs BM25 | holdout | +0.016 | 233 / 82 / 204 | 56% |

Latency is per query (encoding + exact search + top-10) on a laptop CPU.

![nDCG@10 per category, development and holdout](figures/ndcg_by_category.png)

- **The research hypothesis is rejected for MiniLM on this benchmark.** It is consistently worse than BM25, worst on J and LAW, where clauses hinge on a few distinctive terms (court venue, state names, "governed by"). The EDA predicted BM25 would be strong exactly there.
- **CONTRACTS-BERT is slightly better than BM25.** Its gains are consistent in both phases on A, TER and LTD, where wording varies more; it is worse than BM25 on CH in both. Its advantage is small, not robust across contracts (56% on holdout), and shrank from dev to holdout.
- **The benchmark favours in-domain register.** Every query is itself a corpus sentence written in legal language. A model that encodes legal style and topic (CONTRACTS-BERT) or exact terms (BM25) fits it well; a paraphrase-trained encoder does not.

**Paraphrase probe.** Intended-category hits in the top 5 over the eight single-category dev queries: **MiniLM 12, BM25 10, CONTRACTS-BERT 7**. The final subset (P11–P15) confirms the pattern.

- **MiniLM** wins when the user's words differ from the contract's. For "shut down your profile…" it returns deactivation clauses, for "lose money because the website was down" it returns liability exclusions, and for "the rules of England" it returns governing-law clauses. It also handled the off-category privacy query best.
- **BM25** fails on vocabulary mismatch: "shut down" matches "*shut down* servers", "the rules of England" matches company-registration text. It is precise when the query reuses legal terms (class action, 30-day notice, courts of California).
- **CONTRACTS-BERT** often returns generic account or notification sentences. Its cosine scores are compressed (random sentence pairs average 0.73, against 0.19 for MiniLM), the expected behaviour of an MLM-pretrained encoder that was never trained for sentence similarity.
- **Negation and conditions break every method.** "We will never remove your posts without notifying you" retrieves removal-*with-or-without*-notice clauses (MiniLM) or notification sentences. "Unless the law requires it, we do not have to explain…" retrieves unconditional termination clauses. None of the systems models polarity.

**Classifier (test contracts, n = 2,351, 200 unfair).**

| Model | Precision | Recall | F1 | PR-AUC | Accuracy | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| TF-IDF + LR (C = 10, threshold 0.42) | 0.634 | 0.780 | 0.700 | 0.766 | 0.943 | 2061 / 90 / 44 / 156 |
| Same model, threshold 0.5 | 0.665 | 0.725 | 0.694 | 0.766 | 0.946 | 2078 / 73 / 55 / 145 |
| Always negative | 0.000 | 0.000 | 0.000 | 0.085 | 0.915 | 2151 / 0 / 200 / 0 |

- **Dev and test:** dev F1 was 0.747; the drop to test reflects contract shift.
- **Accuracy is uninformative here:** the trivial baseline reaches 91.5%.
- **The strongest features are interpretable:** "terminate", "liable", "remove", "suspend", "discretion", "without notice", "courts".

## 7. Final design

- **Retrieval:** BM25 served by FastAPI, loaded once at startup from `artifacts/corpus.json`. Term statistics are rebuilt deterministically in under a second.
- **POST /search** takes `{query, k}` and returns ranked hits with `group_id`, normalized text, score, method and all source occurrences (contract, position, original sentence). Blank queries, queries over 2,000 characters and any `k` outside the integers 1–50 return 422. Responses state that scores are not probabilities.
- **POST /classify** returns the dataset-label prediction, its probability and the threshold. A missing classifier artifact returns 503 and never blocks search.
- **GET /health** is liveness and **GET /ready** reports the backend, corpus size and classifier availability. **GET /** serves the UI: a textarea, a top-k choice of 5 or 10, the active method shown read-only, ranked result cards with sentence, source and score, and an optional Classify action.
- **Docker:** one `python:3.12-slim` image with pinned dependencies. The image build runs the index build for the selected backend; dense extras and pinned model downloads happen at build time only when a dense backend is selected. The container runs offline as a non-root user with a `/ready` healthcheck.
- **Tests:** 23 tests cover label alignment, misalignment rejection, normalization, provenance grouping, stable ranking, self/same-contract exclusion, metric sanity on controlled examples, split determinism, identical BM25/MiniLM output format, API validation, and the UI. The API tests also run over HTTP against the container: 13/13 passed.

## 8. Trade-offs and limitations

- **What the relevance proxy measures.** Category overlap measures *topical* similarity of annotated unfair clauses, not legal equivalence. It cannot reward relevant sentences that carry no category, and it gives no credit to fair variants (e.g. a 30-day-notice clause for a CH query). Queries are corpus sentences, which favours in-register methods, so the benchmark under-represents how users phrase queries.
- **Benchmark vs. paraphrase tension.** BM25 is a pragmatic compromise: near the best benchmark score, the fastest, no model to ship, and fully explainable, but weak on vocabulary mismatch. MiniLM would serve paraphrase-heavy users better despite its lower benchmark score. A hybrid BM25 + MiniLM fusion is the obvious next experiment, deliberately out of scope here.
- **Selection transparency.** The numeric rule pointed to CONTRACTS-BERT; we overrode it with the pre-registered production gate after the dev probe and before the holdout. The holdout later showed its margin falling below the rule's own thresholds. Both decisions are recorded in `selection.json`.
- **Small, subjective probe.** 15 queries written by the developer, no independent raters and no numeric ratings: diagnostic only.
- **Leakage and dependence.** Excluding same-contract results limits boilerplate leakage, but near-duplicate wording across related companies remains. Sentences are not independent samples, so no significance is claimed.
- **Negation.** No method models polarity or conditions. Negated queries retrieve their opposite.
- **Data quality.** Sentence-splitting fragments are indexed as-is, and one conflicting annotation is unioned and logged.
- **Classifier.** It predicts CLAUDETTE annotations, not legal unfairness. It is binary only, uses n-gram features that miss context, and has threshold-dependent precision/recall.
- **Scale and operations.** Exact search suits ~10k sentences, not millions. A single process holds no concurrency guarantees, and the corpus is static: re-indexing requires a rebuild.
