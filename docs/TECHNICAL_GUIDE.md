# CLAIR Technical Guide and Code Assessment

## 1. Executive summary

CLAIR (Clause Intelligence and Retrieval) is a compact information-retrieval service for Terms-of-Service language. It indexes the CLAUDETTE corpus—9,414 sentences from 50 contracts—and provides two capabilities:

1. retrieve similar corpus sentences for a free-text clause, with source provenance;
2. optionally classify a sentence against CLAUDETTE's binary `potentially unfair` annotation.

It is not a generative system, does not call an LLM, and is not a RAG pipeline. It returns existing corpus sentences plus, on request, a discriminative classification score.

Production uses exact **BM25** over 9,232 normalized sentence groups. The repository also implements and evaluates two exact dense alternatives: `all-MiniLM-L6-v2` and mean-pooled `nlpaueb/bert-base-uncased-contracts`. CONTRACTS-BERT scored best on development category-overlap retrieval, but BM25 was retained because the small improvement did not justify model size, latency, and weaker qualitative probe behavior. The independent classifier is word 1–2-gram TF-IDF plus class-balanced logistic regression.

At runtime, one FastAPI process serves JSON endpoints and a plain HTML/CSS/JavaScript UI. The corpus and model artifacts are built offline; no database, queue, external API, generative model, or runtime network access is needed.

## 2. Scope and conceptual model

The indexed unit is a **single pre-segmented sentence**, not a contract, paragraph, or arbitrary chunk. Exact duplicates after normalization are collapsed into one `SentenceGroup`. Every group retains its original occurrences, so a hit can be traced to its source contract and line position.

The system answers: *which sentences in this fixed 50-contract corpus rank highest against this query under the selected similarity function?* It does not determine enforceability, search current law or contracts, retrieve surrounding paragraphs, or synthesize an answer. The classifier predicts similarity to one dataset's annotation and is not a legal determination.

## 3. Repository structure

```text
app/
  main.py                 FastAPI lifecycle, schemas, routes, static hosting
  data.py                 validation, normalization, grouping, fingerprinting
  retrieval.py            BM25 and dense retrieval implementations
  models.py               model registry and artifact/backend loading
  static/                 dependency-free browser UI
scripts/
  build_index.py          normalized corpus and dense-index builder
  evaluate.py             dev/holdout benchmark and backend selection
  probe.py                qualitative paraphrase probes
  probe_queries.json      prewritten probe definitions
  train_classifier.py     classifier training, tuning, and serialization
data/ToS/                  CLAUDETTE source data and aligned labels
artifacts/                 deployable and locally built artifacts
results/                   experiment reports and per-query outputs
notebooks/exploration.ipynb
tests/                     unit and API smoke tests
Dockerfile                 reproducible single-service image
requirements*.txt          runtime, dense, and development dependency layers
report/report.md           technical report (figures in report/figures/)
CLAIR_Technical_Report.docx  Word version of the technical report
docs/                      this guide and UI screenshots
```

Only `Sentences`, `Labels`, and the eight `Labels_<category>` directories under `data/ToS` are used by application code. `OriginalTaggedDocuments`, `Postags`, and `Trees` are bundled corpus resources but unused.

## 4. Data model and preprocessing

### 4.1 Source contract

For every contract, the loader expects line-aligned UTF-8 files under `Sentences`, `Labels`, and `Labels_A`, `Labels_CH`, `Labels_CR`, `Labels_J`, `Labels_LAW`, `Labels_LTD`, `Labels_TER`, and `Labels_USE`. The only accepted label values are `1` and `-1`.

| Code | Meaning |
|---|---|
| `A` | Arbitration |
| `CH` | Unilateral change |
| `CR` | Content removal |
| `J` | Jurisdiction |
| `LAW` | Choice of law |
| `LTD` | Limitation of liability |
| `TER` | Unilateral termination |
| `USE` | Contract by using |

`load_occurrences()` sorts contract names, validates row counts and label values, and creates one `Occurrence` per sentence. A disagreement between the overall unfair flag and category labels is logged rather than rejected. Tests assert no such disagreement in the bundled corpus.

### 4.2 Normalization

`app.data.normalize()` is shared by corpus construction, queries, and classifier inference. It replaces Penn Treebank bracket/quote tokens, normalizes curly quotes, collapses whitespace, lowercases, rejoins split contractions while preserving negation, and removes selected spaces around punctuation.

It deliberately does not stem, lemmatize, remove stop words, or delete negation. This preserves legally meaningful qualifiers, at the cost of leaving lexical variants distinct for BM25.

### 4.3 Grouping and provenance

`group_duplicates()` keys occurrences by exact normalized text and drops blanks. Group order follows first occurrence order, making indices and score ties deterministic for fixed input.

Each `SentenceGroup` contains a normalized sentence, all `Occurrence` records, and a `group_id` formed from `s_` plus 12 SHA-1 hex characters. Category labels are the union across occurrences; group unfairness is true if any occurrence is unfair.

The built corpus has **9,232 groups from 9,414 occurrences**. One duplicate-label conflict is recorded: the same Facebook/Instagram sentence is `TER`/unfair in one source and fair in the other. It is retained under the union/`any` policy.

`fingerprint()` hashes the path and bytes of every active sentence and label file. The manifest records the hash, but runtime loading does not validate it.

## 5. Build and artifact lifecycle

`scripts/build_index.py`:

1. loads and validates source occurrences;
2. normalizes and groups duplicates;
3. writes `corpus.json` and `conflicts.json`;
4. resolves all, selected, or explicitly listed methods;
5. downloads pinned dense models, encodes every group, and stores NumPy matrices;
6. writes `manifest.json` with counts, fingerprint, preprocessing version, models, selection, and split seed.

BM25 has no persisted index. Vocabulary, document frequencies, and the sparse matrix are rebuilt from `corpus.json` at startup. Dense storage is approximately:

| Method | Model | Embeddings |
|---|---:|---:|
| MiniLM | 91.6 MB | 14.2 MB |
| CONTRACTS-BERT | 440.7 MB | 28.4 MB |

| Artifact | Producer | Consumer |
|---|---|---|
| `corpus.json` | index build | API, evaluation, classifier training |
| `conflicts.json` | index build | human audit |
| `manifest.json` | index build | human/build audit only |
| `selection.json` | dev evaluation | API, Docker, holdout evaluation |
| `models/<method>/` | index build | dense encoder |
| `embeddings_<method>.npy` | index build | dense backend |
| `classifier.joblib` | classifier training | `/classify` |

The checked-in manifest describes the latest selected-only BM25 build even though dense files are present from earlier experimental builds. It records one invocation; it is not a live directory inventory.

## 6. Retrieval subsystem

Every backend supplies `scores(query) -> NumPy array`, one score per group. Ranking and response formatting are shared.

### 6.1 BM25

`BM25Backend` tokenizes normalized text with Unicode `\w+`, builds a sparse term-frequency matrix, and computes Lucene-style non-negative IDF:

`idf(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))`.

It precomputes Okapi saturation/length weights with `k1=1.5`, `b=0.75`. Query terms receive `count × idf`; a sparse matrix-vector product yields every score. These are ranking values, not probabilities.

### 6.2 Dense methods

`MeanPoolingEncoder` loads local Hugging Face tokenizer/model files, tokenizes with padding and truncation at 256 tokens, mean-pools `last_hidden_state` using the attention mask, and L2-normalizes vectors. Bulk input is stably sorted by character length to reduce padding and restored afterward. Default batch size is 64; inference is CPU-only.

MiniLM and CONTRACTS-BERT share this path. For CONTRACTS-BERT, mean pooling is project policy over a base domain model, not a sentence-similarity head trained for this task.

`DenseBackend` encodes a normalized query and uses a full embedding matrix dot product. Because vectors are normalized, this is exact cosine search. Evaluation reuses stored rows when the query is itself a corpus sentence.

### 6.3 Ranking and response

`rank()` sorts descending score then ascending corpus index. An optional eligibility mask sets exclusions to negative infinity; runtime search has no exclusions, while evaluation does.

`format_results()` returns one-based rank, group ID, normalized text, score rounded to six decimals, method, and every occurrence with contract, zero-based position, and original source text.

## 7. Runtime service

### 7.1 Startup

FastAPI's lifespan handler resolves `ARTIFACTS_DIR`, chooses `SEARCH_METHOD` or the frozen selection, loads `corpus.json`, constructs the backend, attempts to load `classifier.joblib`, and marks process-global state ready. Selection falls back to BM25 only if `selection.json` is absent.

Classifier failures are logged and do not block search. Corpus/backend failures abort startup. State is per process, so multiple workers duplicate corpus, matrices, classifier, and any transformer.

### 7.2 HTTP API

| Method | Route | Behavior |
|---|---|---|
| `GET` | `/health` | unconditional process liveness |
| `GET` | `/ready` | backend, corpus count, classifier availability; 503 until ready |
| `POST` | `/search` | score, rank top `k`, attach provenance |
| `POST` | `/classify` | normalize, predict probability, apply stored threshold |
| `GET` | `/` | static HTML UI |
| static | `/static/*` | JavaScript and CSS |

Search requires a stripped, nonblank query of at most 2,000 characters and a strict integer `k` in 1–50 (default 10). Classification applies the same text rules and returns 503 if its optional artifact is unavailable.

Search flow is validation → backend scores every group → deterministic top-k → provenance attachment → response validation. Classification flow is validation → shared normalization → TF-IDF → logistic probability → stored threshold. The artifact is assumed to contain `pipeline` and `threshold`; there is no schema/version validation.

## 8. Browser interface

The dependency-free UI calls `/ready` on load, shows method/group count, and reveals Classify only if available. Search results show normalized text, score, and up to three sources; all occurrences and originals appear in the card tooltip. It converts zero-based API positions to one-based display numbers.

Classification shows probability and threshold with flagged/unflagged styles. Ctrl/Cmd+Enter searches. Corpus data is assigned with `textContent`, avoiding interpretation as HTML. Readiness is checked only once; there is no polling or retry.

## 9. Retrieval evaluation and selection

### 9.1 Protocol

`scripts/evaluate.py` uses seed `20261016` to split the 50 contracts into 25 development and 25 holdout query contracts. The full corpus remains indexed. A query is a category-annotated group whose first occurrence belongs to the active partition.

For each query, the query group is excluded and a candidate is excluded if all its occurrences are confined to a contract represented by the query. A candidate is relevant if it shares at least one category with the query. The primary metric is binary nDCG@10; Precision@5 is secondary.

Results are summarized overall, by category, and by query contract. Pairwise comparisons record nDCG gain, query wins/ties/losses, and the fraction of contracts won. The run also records median/p95 latency, model/index size, parameter count, zero-hit cases, and the largest dense-versus-BM25 swings.

Holdout evaluation requires a frozen selection and refuses to overwrite an existing `holdout.json` unless `--force` is supplied.

### 9.2 Selection and observed results

The registered numeric rule starts with BM25 and switches only if a more complex method improves development nDCG@10 by at least 0.02 and wins on at least 60% of development query contracts. An operational gate follows.

| Method | Dev nDCG@10 | Dev P@5 | Holdout nDCG@10 | Holdout P@5 | Dev median latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6031 | 0.6185 | 0.6193 | 0.6316 | 1.77 ms |
| MiniLM | 0.4864 | 0.5078 | 0.5221 | 0.5437 | 22.41 ms |
| CONTRACTS-BERT | 0.6274 | 0.6519 | 0.6355 | 0.6539 | 108.48 ms |

CONTRACTS-BERT passed the development rule with +0.0243 nDCG@10 and wins on 72% of contracts. The production gate rejected it because that gain did not justify a roughly 441 MB model, much higher latency, and the weakest development paraphrase-probe behavior. The untouched holdout later showed a smaller +0.0161 advantage and 56% contract win share. The holdout did not change the already frozen selection.

### 9.3 Qualitative probes

`scripts/probe.py` runs every backend on prewritten queries from `probe_queries.json`. Development probes cover paraphrase, vocabulary substitution, negation, and conditions across all categories. A final subset was reserved until after holdout and includes an off-category privacy query. Output is JSON plus readable Markdown.

Probe interpretation is manual. The intended-category top-five counts cited by the selection rationale are not calculated or asserted in code.

## 10. Classifier training

The classifier uses a separate seed (`7`) and contract-disjoint 30/10/10 train/dev/test split. `partition_data()` collapses normalized duplicates within each partition and labels a sentence unfair if any occurrence in that partition is unfair. Development text already in training is removed; test text present in either earlier partition is removed. The recorded run purged 14 development and 54 test duplicates.

```text
normalized sentence
  -> word TF-IDF (1–2 grams, min_df=2, sublinear TF)
  -> class-balanced logistic regression
  -> probability of unfair class
```

`C` is selected from `[0.01, 0.1, 1, 10, 100]` by development PR-AUC, with smaller `C` breaking exact ties. The selected model is fitted on training data only. A decision threshold is then chosen on development data to maximize F1, and test is scored once.

The shipped run selected `C=10` and threshold `0.41637`:

| Test metric | Value |
|---|---:|
| Precision | 0.6341 |
| Recall | 0.7800 |
| F1 | 0.6996 |
| PR-AUC | 0.7656 |
| Accuracy | 0.9430 |
| Confusion matrix | TN 2061, FP 90, FN 44, TP 156 |

Only 200 of 2,351 test examples (8.5%) are positive. Accuracy is therefore misleading: the always-negative baseline reaches 91.5% accuracy but zero precision, recall, and F1.

## 11. Packaging and deployment

Dependencies are layered:

- `requirements.txt`: API, numerical stack, scikit-learn, and joblib for BM25/classification;
- `requirements-dense.txt`: CPU PyTorch, Transformers, tokenizers, safetensors, and Hugging Face Hub;
- `requirements-dev.txt`: both runtime layers plus tests, reference sentence-transformers, analysis, plotting, and notebooks.

The Docker build starts from Python 3.12 slim, installs base requirements, conditionally installs dense dependencies from `selection.json`, copies data/code, builds only the selected index inside the image, copies the classifier, enables Hugging Face offline mode, drops to `appuser`, and runs one Uvicorn process. Its health check calls `/ready`, correctly testing backend readiness rather than mere liveness.

Although the API treats classification as optional, the Dockerfile unconditionally copies `artifacts/classifier.joblib`. A Docker build without that file fails before optional runtime behavior can apply.

## 12. Tests and coverage

`test_core.py` checks corpus size, label alignment, misalignment rejection, normalization/negation, duplicate provenance and conflicts, stable ranking, BM25 matching, eligibility, metrics, deterministic splits, and common BM25/MiniLM output shape when the dense index exists.

`test_api.py` runs in-process or against `API_URL`. It checks health/readiness, ranked provenance-rich results, determinism, validation, optional classification, and UI serving.

Coverage gaps include concurrency/load, corrupt artifacts, dense numerical equivalence in the default suite, Docker builds, browser-level behavior/accessibility, security, classifier unit tests, and all-zero/unknown-vocabulary retrieval.

## 13. Limitations and considerations

### 13.1 Retrieval semantics and scale

- **Fixed, narrow corpus:** results cover 50 historical CLAUDETTE contracts, not current law or the broader legal domain.
- **Sentence-only context:** definitions, exceptions, headings, and cross-references around a hit are absent.
- **Uncalibrated scores:** BM25 and cosine scores are only within-method ordering signals; they are neither probabilities nor comparable across methods.
- **No relevance threshold:** the API always returns top `k`. If every BM25 token is out of vocabulary, all scores are zero and the first `k` groups are returned by index order. A response therefore does not guarantee lexical overlap, and the UI empty-state is normally unreachable for a nonempty corpus.
- **Exact O(N) search:** every query scores 9,232 groups and performs a full sort. This is suitable now but not for a much larger corpus without top-k/ANN changes.
- **Lexical sensitivity:** BM25 has no synonym expansion, lemmatization, spelling correction, or phrase model.
- **Dense truncation:** inputs are silently truncated at 256 model tokens even though HTTP validation permits 2,000 characters.
- **Identity collision:** 48-bit truncated SHA-1 IDs have no explicit collision check.

### 13.2 Data and evaluation assumptions

- Category overlap is used as relevance, though it need not equal functional or topical similarity for a user.
- Multi-label relevance is binary: one shared category counts the same as several.
- Conflicting duplicate annotations are unioned, favoring recall but broadening group labels.
- A group's first occurrence determines query partition assignment; cross-contract duplicates receive one deterministic assignment.
- The searchable collection is the full corpus while query source contracts are split. This is a transductive retrieval benchmark, not unseen-corpus generalization.
- There are no confidence intervals, bootstrap estimates, or significance tests; small differences should not be overinterpreted.
- Precision@5 always divides by five, even if a hypothetical query had fewer than five eligible relevant items.

### 13.3 Classifier interpretation

- The model learns lexical correlates of one historical annotation scheme and its eight categories; it is not legal reasoning.
- Class weighting and an F1-selected threshold favor recall. Test precision near 0.63 implies material false positives under dataset labels.
- Other languages, jurisdictions, contract types, and drafting eras can be out of distribution.
- Word n-grams have limited ability to model long-range scope, nested exceptions, or subtle conditions.
- The reported probability is not separately calibrated on held-out data.

### 13.4 Artifact integrity

- Runtime does not verify the manifest fingerprint or preprocessing version.
- Dense loading checks row count only—not width, normalization, model revision, corpus fingerprint, or group order. A stale same-row-count matrix could silently corrupt results.
- `selection.json` and classifier dictionary structure are trusted; invalid content fails startup or inference rather than producing a controlled compatibility error.
- `joblib` uses pickle-based loading and must only deserialize trusted files.
- The holdout run-once rule depends only on a local file and is bypassable with `--force` or file removal; it is governance by convention.

### 13.5 Operation and security

- There is no authentication, authorization, rate limiting, quota, audit trail, or tenant isolation. An untrusted deployment needs a gateway.
- There is no explicit CORS policy; the bundled same-origin UI works, but cross-origin use needs configuration.
- `/health` reports success before readiness; routing must use `/ready`.
- Synchronous endpoints run in FastAPI's thread pool, but CPU-heavy dense inference can still constrain concurrent throughput.
- Multiple workers duplicate memory, particularly expensive for transformers.
- Required-artifact startup is fail-fast with no degraded search mode, retry, or detailed readiness error.
- Every occurrence is returned for each hit, with no provenance cap or pagination.
- Observability is limited to logging: no metrics, tracing, structured audit events, or drift monitoring.

### 13.6 UI

- The UI offers 2, 5, 10, or 20 results, while the API supports 50.
- Full provenance exists only in a hover/title tooltip, weak for touch and accessibility.
- There are no category filters, surrounding context, explanations, exports, or annotations on retrieved hits.
- Initial readiness failure has no automatic retry.

## 14. Extension points

Natural seams include adding another `scores()` backend, replacing exact dense search with ANN, validating/versioning artifacts, adding explicit no-match behavior, attaching neighboring sentences, retraining/calibrating on broader data, isolating dense inference, and adding gateway security and telemetry.

Changes to normalization, grouping, group order, pooling, label policy, or corpus content should be treated as an index-format change: bump the preprocessing version, rebuild all dependent artifacts, repeat development selection, and evaluate the frozen choice on a genuinely untouched holdout.

## 15. Reproduction

The intended Python 3.12 workflow is:

```bash
python scripts/build_index.py
python scripts/evaluate.py --phase dev
python scripts/probe.py --subset dev
python scripts/evaluate.py --phase holdout
python scripts/probe.py --subset final
python scripts/train_classifier.py
python -m pytest -q
```

Production-style local execution is:

```bash
python scripts/build_index.py --methods selected
uvicorn app.main:app --port 8000
```

`SEARCH_METHOD=bm25|minilm|contracts_bert` overrides selection for experiments, but dense artifacts must already exist. `ARTIFACTS_DIR` redirects runtime loading; the offline scripts otherwise use repository defaults except where they expose their own path arguments.

## 16. Assessment

CLAIR is a deliberately small, readable, reproducible retrieval experiment promoted into a lightweight service. Its strongest properties are conservative preprocessing, provenance, deterministic ranking, contract-disjoint evaluation, pinned models, explicit selection trade-offs, offline deployment, and clean separation of retrieval from classification.

Its production limits derive mainly from corpus and annotation scope. BM25 is defensible for this data and operating envelope, but the service should be treated as a corpus exploration/research demonstrator. Before higher-stakes or public deployment, the priorities are explicit no-match handling, artifact compatibility checks, security controls, observability, contextual retrieval, broader validation, and stronger communication of legal/statistical uncertainty.
