# Router v3: retraining round 2

- **Date:** 2026-11-20T05:23:50+00:00
- **Champion before this round:** v2
- **Candidate:** v3 (`adaptos-router`)
- **Gate decision:** REJECTED (champion retained: failed improvement)
- **Action taken:** champion v2 retained
- **MLflow run:** `757e69f14da94909a68786c3e776b9c5` (experiment `adaptos-router`)
- **Evidence:** [`reports/router_v3/`](../../reports/router_v3/)

Workflow and metric choice: [ASSESSMENT_REPORT.md](../ASSESSMENT_REPORT.md).

## Task A: new data batch

Batch 2 takes 40 new requests per label from sources the router was never trained on. Each batch is disjoint from earlier ones.

| Label | Source | Raw rows | Excluded category | Missing values | Duplicate IDs | Duplicate texts | Overlap with old data | Clean pool |
|---|---|---|---|---|---|---|---|---|
| math | `ChilleD/SVAMP` | 300 | 0 | 0 | 0 | 0 | 0 | 300 |
| sql | `gretelai/synthetic_text_to_sql` | 5851 | 0 | 0 | 0 | 0 | 0 | 5851 |
| summarize | `knkarthick/samsum` | 819 | 0 | 0 | 0 | 0 | 0 | 819 |
| other | `HuggingFaceH4/no_robots` | 500 | 41 | 0 | 0 | 0 | 0 | 459 |

Required columns were present in every source (`missing_columns` is empty in `01_data_validation.json`).

- **Batch size:** 160 (train 112 / held out 48)
- **Target distribution:** math 40, other 40, sql 40, summarize 40

## Task B: champion v2 on the new batch

| Split | n | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| new batch (all) | 160 | 0.9750 | 0.9756 | 0.9750 | 0.9750 |
| new batch holdout | 48 | 0.9792 | 0.9808 | 0.9792 | 0.9791 |
| original test set | 400 | 0.9975 | 0.9975 | 0.9975 | 0.9975 |

Per class on the new batch:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| math | 1.0000 | 1.0000 | 1.0000 | 40 |
| other | 0.9737 | 0.9250 | 0.9487 | 40 |
| sql | 1.0000 | 1.0000 | 1.0000 | 40 |
| summarize | 0.9286 | 0.9750 | 0.9512 | 40 |

Confusion matrix on the new batch:

| true \ predicted | math | other | sql | summarize |
|---|---|---|---|---|
| **math** | 40 | 0 | 0 | 0 |
| **other** | 0 | 37 | 0 | 3 |
| **sql** | 0 | 0 | 40 | 0 |
| **summarize** | 0 | 1 | 0 | 39 |

Sample misrouted requests:

- `summarize` → `other`: Can you give me a short summary of this chat?  Adelina: Hi handsome. Where you you come from? Cyprien: What do…
- `other` → `summarize`: Write an email thanking Shanis, the member of your company who previously handled payroll, for her consistency…
- `other` → `summarize`: Classify this tweet as either political or non-political.  President Biden @POTUS · 4h Our economy should be o…
- `other` → `summarize`: Mrs. Pavlova is a chatbot for adult beginner ballet students and answers questions that adult beginner ballet …

## Task C: candidate v3

Same pipeline as the original router: MiniLM embeddings, logistic regression with balanced class weights, C chosen on the original eval split.

| Training data | Rows |
|---|---|
| original router training set | 3200 |
| earlier new batches (train part) | 112 |
| this batch (train part) | 112 |
| **total** | **3424** |

- Chosen C: 10.0
- Candidate artifact: `artifacts/router_candidates/round2-32f02daf9e7e/router.json` (copy in `reports/router_v3/candidate_router.json`)
- Registered as `adaptos-router` v3, dataset version `32f02daf9e7e`

| Split | n | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| new batch holdout | 48 | 0.9792 | 0.9808 | 0.9792 | 0.9791 |
| original test set | 400 | 0.9950 | 0.9950 | 0.9950 | 0.9950 |

## Task D: quality gate

Primary metric: **macro_f1**.

| Split | Champion v2 | Candidate v3 | Δ |
|---|---|---|---|
| new_holdout | 0.9791 | 0.9791 | +0.0000 |
| original_test | 0.9975 | 0.9950 | -0.0025 |

| Check | Result | Rule |
|---|---|---|
| floor | pass | candidate original_test macro_f1 0.9950 >= 0.95 |
| no_regression | pass | candidate original_test macro_f1 0.9950 >= champion 0.9975 - 0.005 |
| improvement | FAIL | candidate new_holdout macro_f1 0.9791 >= champion 0.9791 + 0.01 |

**Decision:** champion retained: failed improvement.

**Action:** champion v2 retained. The decision is recorded in `reports/router_v3/04_gate_decision.json`, appended to `reports/gate_decisions.jsonl`, and stored as tags on the MLflow model version before any alias is moved.
