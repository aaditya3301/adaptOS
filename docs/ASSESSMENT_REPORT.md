# Model-quality monitoring and retraining: the router

MLOps practical assessment. This document explains the workflow added to AdaptOS for tasks A–E.
The per-round results are in [`docs/reports/`](reports/README.md), one report per router
version.

## 1. What is monitored and retrained

AdaptOS sends every request to a **router**. The router is a classifier: MiniLM sentence
embeddings feed a multinomial logistic regression with four classes (`math`, `sql`,
`summarize`, `other`). Its output decides which LoRA adapter answers the request, so a
misrouted request gets an answer from the wrong model. Router v1 was trained on GSM8K,
sql-create-context, DialogSum and Dolly-15k, and scored 99.75% on its own test set.

The scenario: the router is deployed, and new labelled requests keep arriving from sources it
never saw. Each **round** of the workflow is one new incoming batch.

| Label | Training source (v1) | New incoming source | What changes |
|---|---|---|---|
| math | GSM8K | SVAMP | different word-problem style |
| sql | sql-create-context | gretel synthetic_text_to_sql | schemas come with `INSERT` rows |
| summarize | DialogSum | SAMSum | chat-app messages, varied instructions |
| other | Dolly-15k | no_robots | different general requests |

Only the small test file of each source is downloaded (~3 MB total), at a pinned revision. A
round uses 40 requests per label (160 per batch). Batches never overlap, so rounds 1–4 see 640
different requests in total.

## 2. Workflow

```mermaid
flowchart TD
    A[New batch round N<br/>pinned HF sources] --> V{Task A: validate<br/>columns, missing values,<br/>duplicate IDs/texts,<br/>overlap with old data}
    V -->|clean| S[Batch: 40 per label<br/>70% train / 30% holdout]
    S --> B[Task B: champion from<br/>MLflow registry scores the batch<br/>accuracy, P, R, F1, confusion]
    S --> C[Task C: retrain<br/>original train + all batch train parts<br/>same embedder, same LR + C search]
    C --> R[(MLflow run + new<br/>registered version<br/>champion alias untouched)]
    B --> D{Task D: gate on macro-F1<br/>holdout + original test}
    R --> D
    D -->|all checks pass| E[record decision, then<br/>challenger alias, or<br/>champion with --promote]
    D -->|any check fails| K[record decision,<br/>keep champion]
    E --> P[reports/router_vN/*.json<br/>docs/reports/router_vN.md]
    K --> P
```

Command (one round):

```
python -m adaptos.retraining.batch_retrain --round N --promote
```

Without `--promote`, an eligible candidate only gets the `challenger` alias, and a person
decides whether to promote it. With `--promote`, it becomes `champion` and the old champion is
kept as `previous`, so `/admin/rollback` can undo it in one step. In both cases the decision is
written down **before** any alias moves.

### Task A: prepare new data (`prepare_data`, `validate_source`)
- Each source file is downloaded at a pinned revision and turned into the request text a user
  would send, in the same format as the training data (for example `<schema>\n\nQuestion: <q>`).
- Checks: required columns must exist (missing ones stop the run), rows with null or blank
  values are counted and dropped, duplicate IDs and duplicate request texts are dropped, and
  requests already in the router's train/eval/test data are dropped (no leakage).
- `no_robots` rows in the `Summarize` and `Coding` categories are excluded, because those
  belong to the summarize and sql adapters.
- The script prints the batch size, target distribution and split sizes. Per-source counts are
  saved in `01_data_validation.json`.

### Task B: evaluate the existing model (`evaluate`, `classification_metrics`)
- The current `champion` version is loaded from the MLflow Model Registry, just as the gateway
  loads it.
- It is scored on the whole new batch, on the holdout part, and on the original test set:
  accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, and the confusion
  matrix. Saved as `02_champion_evaluation.json` and in the Markdown report, along with sample
  misrouted requests.

### Task C: retrain (`run_round`)
- Training data = the router's original training set (with the same summarize-prefix
  augmentation as before) + the train part of **every batch received so far**.
- The pipeline is unchanged (`train_router.fit_classifier`): same embedding model and revision,
  logistic regression with balanced class weights, C chosen from {0.1, 1, 10} on the original
  eval split.
- The candidate is saved separately in `artifacts/router_candidates/round{N}-{data hash}/`
  (copied to `reports/router_vN/candidate_router.json`). It is logged to MLflow (experiment
  `adaptos-router`, run `router-retrain-roundN`, with params, both models' metrics, the weights
  and the report) and registered as a new version of `adaptos-router`.

### Task D: quality gate (`evaluation/gate.py: decide_router`)
All three checks must pass, otherwise the champion stays:

| Check | Rule | Why |
|---|---|---|
| floor | candidate macro-F1 on original test ≥ 0.95 | same absolute bar as the original router gate |
| no_regression | candidate original-test macro-F1 ≥ champion − 0.005 | learning the new traffic must not break the old traffic (catastrophic forgetting) |
| improvement | candidate holdout macro-F1 ≥ champion + 0.01 | retraining has to show a gain on data neither model trained on, or it is not worth a deployment |

The decision, every check, both models' scores and the action taken are saved to
`04_gate_decision.json`, appended to the audit log `reports/gate_decisions.jsonl`, and stored as
tags (`gate_decision`, `gate_reason`, `gate_action`) on the registered model version.

**Why macro-F1.** The router has four classes and every misroute is equally bad: a summary sent
to the SQL adapter is as wrong as a SQL query sent to the base model. Accuracy can stay high
while one class fails. For example, if `other` requests are absorbed by `summarize`, accuracy
falls by only a quarter of that class's error rate, but that class's F1 drops sharply. Macro-F1
averages the per-class F1 scores, so each class counts equally, and it penalises both false
positives (precision: requests stolen from another class) and false negatives (recall: requests
lost). Accuracy, precision and recall are still reported for every split.

**Why compare on the holdout.** The candidate is trained on part of the new batch, so comparing
on the whole batch would favour it unfairly. The 30% holdout is unseen by both models, which
makes the comparison fair. The original test set checks the other direction: that nothing was
forgotten.

**Limitation.** The holdout is small (48 requests, 12 per label) to keep each round to a few
minutes on CPU. One request more or less changes macro-F1 by about 0.02, so the 0.01 threshold
in practice means "at least one more request routed correctly, with no loss on the old test
set". A production system would use a larger holdout or a significance test.

## 3. Evidence

| Assessment item | Where |
|---|---|
| Successful execution | console log of each round; MLflow runs `router-retrain-round1..4` |
| Evaluation report | `docs/reports/router_vN.md`, `reports/router_vN/02_champion_evaluation.json`, `03_candidate_evaluation.json` |
| Candidate model artifact | `reports/router_vN/candidate_router.json`; MLflow run artifact `router/`; registry version N |
| Quality-gate decision | `reports/router_vN/04_gate_decision.json`, `reports/gate_decisions.jsonl`, model-version tags |
| Results across rounds | [`docs/reports/README.md`](reports/README.md) |

## 4. Files

| File | Role |
|---|---|
| `configs/new_batch.yaml` | sources, revisions, batch size, gate thresholds |
| `src/adaptos/retraining/batch_retrain.py` | tasks A–D and report generation |
| `src/adaptos/evaluation/gate.py` (`decide_router`) | the gate rule (pure function) |
| `tests/test_router_gate.py` | gate unit tests |
| `python tasks.py batch-retrain` | the same run through the task runner (`ROUND=N`) |
