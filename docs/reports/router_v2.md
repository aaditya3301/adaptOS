# Router v2: retraining round 1

- **Date:** 2026-11-20T05:17:53+00:00
- **Champion before this round:** v1
- **Candidate:** v2 (`adaptos-router`)
- **Gate decision:** ELIGIBLE (eligible: new_holdout macro_f1 0.9181 -> 0.9383, no regression)
- **Action taken:** promoted to champion (v1 kept as 'previous' for rollback)
- **MLflow run:** `d31ae9005bc64319a2af8b6d7e705306` (experiment `adaptos-router`)
- **Evidence:** [`reports/router_v2/`](../../reports/router_v2/)

Workflow and metric choice: [ASSESSMENT_REPORT.md](../ASSESSMENT_REPORT.md).

## Task A: new data batch

Batch 1 takes 40 new requests per label from sources the router was never trained on. Each batch is disjoint from earlier ones.

| Label | Source | Raw rows | Excluded category | Missing values | Duplicate IDs | Duplicate texts | Overlap with old data | Clean pool |
|---|---|---|---|---|---|---|---|---|
| math | `ChilleD/SVAMP` | 300 | 0 | 0 | 0 | 0 | 0 | 300 |
| sql | `gretelai/synthetic_text_to_sql` | 5851 | 0 | 0 | 0 | 0 | 0 | 5851 |
| summarize | `knkarthick/samsum` | 819 | 0 | 0 | 0 | 0 | 0 | 819 |
| other | `HuggingFaceH4/no_robots` | 500 | 41 | 0 | 0 | 0 | 0 | 459 |

Required columns were present in every source (`missing_columns` is empty in `01_data_validation.json`).

- **Batch size:** 160 (train 112 / held out 48)
- **Target distribution:** math 40, other 40, sql 40, summarize 40

## Task B: champion v1 on the new batch

| Split | n | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| new batch (all) | 160 | 0.9625 | 0.9634 | 0.9625 | 0.9627 |
| new batch holdout | 48 | 0.9167 | 0.9237 | 0.9167 | 0.9181 |
| original test set | 400 | 0.9975 | 0.9975 | 0.9975 | 0.9975 |

Per class on the new batch:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| math | 1.0000 | 1.0000 | 1.0000 | 40 |
| other | 0.9048 | 0.9500 | 0.9268 | 40 |
| sql | 1.0000 | 0.9750 | 0.9873 | 40 |
| summarize | 0.9487 | 0.9250 | 0.9367 | 40 |

Confusion matrix on the new batch:

| true \ predicted | math | other | sql | summarize |
|---|---|---|---|---|
| **math** | 40 | 0 | 0 | 0 |
| **other** | 0 | 38 | 0 | 2 |
| **sql** | 0 | 1 | 39 | 0 |
| **summarize** | 0 | 3 | 0 | 37 |

Sample misrouted requests:

- `sql` → `other`: CREATE TABLE unsuccessful_logins (id INT, login_country VARCHAR(20), system_target VARCHAR(5)); INSERT INTO un…
- `summarize` → `other`: TL;DR of the following messages:  Parker: yo do you know anything 'bout the arrowverse Jason: yea Parker: do y…
- `summarize` → `other`: Write a one-paragraph recap of this dialogue:  Haley: I found this old photo on my computer - look how cute Be…
- `summarize` → `other`: TL;DR of the following messages:  Mazie: Me and mah girls are having a drink tonight. Lee: Oh really? Where? M…
- `other` → `summarize`: I need to text my dad that I just got a flat tire and need his help. He might be angry so can you write it for…

## Task C: candidate v2

Same pipeline as the original router: MiniLM embeddings, logistic regression with balanced class weights, C chosen on the original eval split.

| Training data | Rows |
|---|---|
| original router training set | 3200 |
| earlier new batches (train part) | 0 |
| this batch (train part) | 112 |
| **total** | **3312** |

- Chosen C: 10.0
- Candidate artifact: `artifacts/router_candidates/round1-6db75ae812fc/router.json` (copy in `reports/router_v2/candidate_router.json`)
- Registered as `adaptos-router` v2, dataset version `6db75ae812fc`

| Split | n | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| new batch holdout | 48 | 0.9375 | 0.9407 | 0.9375 | 0.9383 |
| original test set | 400 | 0.9975 | 0.9975 | 0.9975 | 0.9975 |

## Task D: quality gate

Primary metric: **macro_f1**.

| Split | Champion v1 | Candidate v2 | Δ |
|---|---|---|---|
| new_holdout | 0.9181 | 0.9383 | +0.0202 |
| original_test | 0.9975 | 0.9975 | +0.0000 |

| Check | Result | Rule |
|---|---|---|
| floor | pass | candidate original_test macro_f1 0.9975 >= 0.95 |
| no_regression | pass | candidate original_test macro_f1 0.9975 >= champion 0.9975 - 0.005 |
| improvement | pass | candidate new_holdout macro_f1 0.9383 >= champion 0.9181 + 0.01 |

**Decision:** eligible: new_holdout macro_f1 0.9181 -> 0.9383, no regression.

**Action:** promoted to champion (v1 kept as 'previous' for rollback). The decision is recorded in `reports/router_v2/04_gate_decision.json`, appended to `reports/gate_decisions.jsonl`, and stored as tags on the MLflow model version before any alias is moved.
