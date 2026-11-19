# AdaptOS: Project Report

**Self-evolving LoRA switchboard.** One base LLM with task-specific LoRA adapters, a router that picks the adapter for each request, and an MLOps loop that monitors answer quality and retrains an adapter when it degrades.

All numbers below were measured on this project's stack: a laptop CPU (AMD Ryzen 5 5600H, 16 GB) for serving, and temporary AWS T4 GPU instances for training and evaluation.

## 1. MLOps lifecycle

| Stage | Implementation | Versioned / tracked in |
|---|---|---|
| Data | Pinned Hugging Face revisions, cleaning, disjoint splits, content-hash versions | MLflow `adaptos-data` (dataset version, drop counts, files) |
| Training | PEFT LoRA on CPU, QLoRA (4-bit NF4) on GPU | MLflow `adaptos-training` (params, loss curves, system metrics, git commit, dataset version, base-model revision) |
| Versioning | One registered model per adapter + router | MLflow Model Registry (`champion`, `previous`, `challenger` aliases) |
| Evaluation | Task metrics on fixed golden + drift sets, candidate vs champion vs base model | MLflow `adaptos-evaluation` (metrics, per-example predictions) |
| Promotion gate | Minimum score, no regression, must improve golden or drift | Version tags (`gate_decision`, `gate_reason`) |
| Deployment | Docker Compose; gateway follows `champion` aliases; hot-swap and rollback without restart | Prometheus `adaptos_live_model_version` |
| Monitoring | Online quality checks + feature drift on rolling windows | Postgres request log, Prometheus, Grafana, alert rules |
| Retraining | Controller: alert → retrain (warm start + new data + rehearsal) → gate → hot-swap | MLflow `adaptos-retraining` (trigger reason, outcome, linked runs) |
| CI | ruff, pytest (130 tests), Docker image builds | GitHub Actions |

## 2. Data

Three tasks, each pinned to a dataset commit and split into `train` (800), `eval` (200), `golden` (100, fixed canary set), `drift_train` (200) and `drift_eval` (100). The drift slices hold a kind of request the first adapters never train on.

| Task | Source | Held-out drift slice | Dropped while cleaning |
|---|---|---|---|
| `sql` | b-mc2/sql-create-context | aggregation queries (29% of data) | 33 queries that do not run on their schema |
| `summarize` | knkarthick/dialogsum | conversations with 14+ turns | 58 duplicates, 361 too long |
| `math` | openai/gsm8k | problems with 5+ steps | none |

Rebuilding the datasets on a different machine (Linux on AWS) produced the same content hashes, so the pipeline is reproducible across machines.

## 3. Training

| | CPU (laptop, fp32 LoRA) | GPU (AWS T4, QLoRA) |
|---|---|---|
| Time per step (16 examples) | 29–72 s | ~1.3 s |
| All three adapters, 800 examples each | ~2 h 10 min (estimated) | ~3.5 min (about 37× faster) |

LoRA r=8 on the attention projections trains 0.22% of the parameters. Eval loss before → after: sql 0.363 → 0.104, summarize 1.534 → 1.188, math 0.736 → 0.509. Adapters trained with QLoRA on the GPU are served on the full-precision base model on the CPU.

## 4. Evaluation and promotion gate

Metrics: **SQL execution match** (predicted and reference query return the same rows on 5 synthetic databases), **ROUGE-L** for summaries, and **final-answer accuracy** for math.

The SQL databases are filled with rows that satisfy the reference query's conditions. Without that, empty results made wrong queries look right. Measured by deliberately breaking reference queries:

| Wrongly accepted queries | Random rows | Condition-satisfying rows |
|---|---|---|
| wrong literal | 11% | 1% |
| `=` changed to `<>` | 14% | 5% |
| wrong aggregate | 22% | 1% |

Champion v1 results (100 examples per set):

| Adapter | Golden: base model → adapter | Drift slice: base model → adapter |
|---|---|---|
| sql | 0.45 → **0.70** | 0.34 → 0.18 |
| summarize | 0.17 → **0.30** | 0.19 → 0.27 |
| math | 0.48 → 0.47 | 0.16 → 0.21 |

Findings:
- sql and summarize clearly benefit from their adapters.
- The math adapter mostly teaches the answer format; the base model is already as accurate.
- The sql adapter is worse than the base model on aggregation queries, because it never saw them in training.

**Gate rules.** A candidate is promoted only if:
- its golden score reaches the task minimum;
- it does not regress more than 0.02 on golden against the champion;
- it improves golden or drift by at least the minimum delta.

## 5. Router

The router embeds each request with all-MiniLM-L6-v2 and classifies it with a logistic regression into `sql`, `summarize`, `math` or `other`. Requests labelled `other` (a general class taken from a pinned Dolly-15k slice) and requests below 0.6 confidence go to the plain base model. The router is stored as JSON weights, not a pickle.

| Test | Accuracy |
|---|---|
| Held-out test, 4 classes | 99.8% |
| Drift requests (must keep their task) | 100% |
| Summaries asked without the instruction prefix | 98.0% |

Latency is 27 ms per request on CPU.

The threshold was chosen by measurement. Raising it from 0.6 to 0.8 lowers accuracy on real requests by 0.6% and catches only 1 of 5 extra vague requests, so 0.6 was kept.

## 6. Serving

| Precision on CPU | Speed | Memory |
|---|---|---|
| fp32 | 5.3 tokens/s | 2.28 GB |
| **bf16 (used)** | **6.5 tokens/s** | **1.36 GB** |

- **Models in memory:** the gateway keeps the base model in memory and puts the champion adapter of each task on top of it.
- **Hot-swap:** a new version is loaded next to the old one. Traffic switches to it, then the old one is unloaded. Hot-swap and rollback were both demonstrated live without restarting the gateway.
- **Request log:** every request is stored in Postgres with the adapter version, router version, routing confidence, quality and feedback.

## 7. Monitoring

There is no reference answer in production, so each adapter is watched through two signals over its last 50 requests (live version only):

- **Online quality (reference-free).**
  - **sql:** the query runs on the request's schema and uses an aggregate when the question asks for one.
  - **summarize:** the length fits the conversation and only real speakers are mentioned.
  - **math:** there is a final answer and every `a op b = c` step is correct.
  - User feedback overrides the score.
- **Feature drift.** For each request feature, the shift of the window's mean from the live version's training data, in training standard deviations. The largest shift is the drift score.

Calibration on the evaluation outputs (normal golden set vs drift slice):

| Adapter | Online quality: normal → drift | Feature drift: normal p99 → drift |
|---|---|---|
| sql | 0.93 → 0.68 | 0.36 → 2.81 (`asks_aggregate`) |
| summarize | 0.90 → 0.87 | 0.37 → 2.52 (`turns`) |
| math | 0.87 → 0.79 | 0.45 → 0.86 (`words`) |

**Negative result.** Sentence-embedding distance to the training data was also tested as a drift signal. It flagged *fewer* drifted requests than normal ones, because the model reads only the first 256 tokens and the topics overlap, so it is not used.

Live run (Prometheus history), with normal SQL traffic followed by aggregation questions:

| | Window quality | Drift | State |
|---|---|---|---|
| Normal traffic | 0.91 | 0.25 | ok |
| Drift arriving | 0.86 | 1.07 | **ALERT** (drift fired first) |
| One minute later | 0.78 | 1.86 | **ALERT** |

## 8. Automatic retraining

The controller saw the sql alert and ran the pipeline on an AWS T4:
1. Warm start from v1.
2. Train on 200 new aggregation examples plus 200 replayed original examples.
3. Evaluate against v1 and run the gate.
4. Hot-swap the gateway.

The whole run took 6.8 minutes.

| | v1 (before) | v3 (after) |
|---|---|---|
| Golden execution match | 0.70 | **0.80** |
| Drift-slice execution match | 0.18 | **0.47** |
| Same drifted traffic: window quality | 0.78 | **0.95** |
| Same drifted traffic: drift score | 1.86 | **0.74** |
| Monitor | ALERT | **ok** |

Rehearsal (replaying old examples) improved the old task as well as the new one. The registry kept v1 as `previous` for rollback.

Safeguards:
- A 30-minute cooldown and at most 3 runs per adapter per day.
- A failed pipeline never swaps.
- User corrections are validated before use, e.g. a corrected SQL query must run on the request's schema.

## 9. Reproducibility and provenance

- **Pinned inputs:** dataset revisions, base model, embedding model and the other-class dataset are all pinned to commits.
- **Content-hash dataset versions.** Unchanged data is detected and not re-registered, and `load_split` refuses data that no longer matches its manifest.
- **Full run metadata.** Every run records its git commit, dataset version, base-model revision and prompt version; training runs also log system metrics.
- **Linked runs.** Retraining runs link to their training and evaluation runs, and model versions link back to the retraining run that created them.
- **CI:** lint, 130 tests and Docker builds on every push. Tests run offline, using tiny models, fake embedders, SQLite and a fake registry.

## 10. Design decisions

| Decision | Reason |
|---|---|
| LoRA + PEFT serving instead of vLLM; QLoRA only on GPU | No local NVIDIA GPU; QLoRA and vLLM need CUDA. The backends are configurable. |
| Train on temporary AWS GPUs, log to local MLflow over SSH tunnels | ~37× faster than the laptop CPU, about $0.10–0.20 per run, nothing left running |
| bf16 serving on CPU | Measured faster and 40% smaller than fp32 |
| Feature drift instead of embedding drift | Embedding drift did not separate the data (measured) |
| Drift reference saved with each adapter version | Retraining on new data automatically moves the baseline |
| Warm start + rehearsal for retraining | Learns the new kind of request without forgetting the old one |

## 11. Limitations and future work

- **Model size.** The 0.5B model is small. The math adapter adds no accuracy, so a bigger base model or a reasoning-focused dataset would help.
- **Heuristic quality checks.** They are calibrated but still heuristics. The summarize quality signal is weak; drift is its main signal.
- **Labeled data for retraining.** It comes from a held-out pool that plays the role of a labeling team. Real deployments would use human labeling of flagged requests and user corrections, which the pipeline already supports.
- **Single process.** One gateway process generates sequentially. For more traffic, use vLLM multi-LoRA on a GPU (the `inference: vllm` backend slot).
- **Vague requests.** Something like "help with my homework" can reach an adapter.
- **Host-side controller.** The controller runs on the host. In production it would be a scheduled job (e.g. a cron container or Airflow) with secrets management for the admin token.

## 12. Reproduce

```bash
python tasks.py install && python tasks.py up
python tasks.py data                     # datasets -> MLflow
scripts/aws_gpu_run.sh "adaptos.training.train_adapter --adapter all --device cuda --backend qlora"
scripts/aws_gpu_run.sh "adaptos.evaluation.evaluate --adapter all --device cuda --with-baseline"
python tasks.py router                   # router -> MLflow
python scripts/demo.py --executor aws    # guided end-to-end demo
```
