# AdaptOS

Self-evolving LoRA switchboard: one base LLM with task-specific LoRA adapters, a router that picks
the right adapter per request, and an MLOps loop that monitors answer quality and retrains an
adapter when it degrades.

**Pipeline:** fine-tuning → MLflow versioning → evaluation → deployment → monitoring → retraining

## Stack

PEFT (LoRA) · Transformers · MLflow · FastAPI · Postgres · Prometheus · Grafana · Docker

Base model: `Qwen/Qwen2.5-0.5B-Instruct`. Runs fully on CPU.

## Adapters

| Adapter | Dataset | Metric |
|---|---|---|
| `sql` | `b-mc2/sql-create-context` | execution match |
| `summarize` | `knkarthick/dialogsum` | ROUGE-L |
| `math` | `openai/gsm8k` | answer accuracy |

Each dataset is pinned to a source revision, cleaned, split into `train / eval / golden`, and
versioned by content hash in MLflow. A held-out slice per task (`drift_train / drift_eval`)
simulates a new kind of request for the retraining demo.

## Training and evaluation

- **Training:** LoRA (r=8, attention projections) on CPU, or QLoRA (4-bit base) on a GPU. Every
  run logs parameters, loss curves, system metrics, dataset version and base-model revision, and
  registers a new version of `adaptos-adapter-<task>` in the MLflow Model Registry.
- **Evaluation:** the newest version (candidate), the current `champion` and the plain base model
  are scored on the fixed `golden` set and the `drift_eval` set. Predictions are logged per example.
- **Promotion gate:** the candidate becomes `champion` only if it reaches the task's minimum score,
  does not regress on `golden`, and improves `golden` or `drift_eval`. The old champion is kept as
  `previous` for one-step rollback.
- **GPU runs:** `scripts/aws_gpu_run.sh "<module> <args>" ...` runs any step on a temporary AWS T4
  instance, logging into the local MLflow through an SSH tunnel; the instance is always terminated.

Current champions (v1, primary metric):

| Adapter | Golden: base → adapter | Drift slice: base → adapter |
|---|---|---|
| `sql` | 0.45 → **0.70** | 0.34 → 0.18 |
| `summarize` | 0.17 → **0.30** | 0.19 → 0.27 |
| `math` | 0.48 → 0.47 | 0.16 → 0.21 |

The adapters have never seen their drift slice, which makes them weaker there. The `sql`
adapter, trained without aggregation queries, does even worse than the base model on them.
That gap is what monitoring detects and retraining fixes.

## Router

Each request is embedded with `all-MiniLM-L6-v2` and classified by a logistic regression into
`sql`, `summarize`, `math` or `other`. General requests (`other`, from Dolly-15k) and
low-confidence ones (< 0.6) go to the plain base model. The router is versioned, gated
(test accuracy ≥ 0.95) and promoted in the MLflow registry like the adapters, and is stored as
plain JSON weights.

| Router v1 | Accuracy |
|---|---|
| Test set (4 classes) | 99.8% |
| Drift requests (must keep their task) | 100% |
| Summaries without the instruction prefix | 98.0% |

Latency is about 27 ms per request on CPU. The 0.6 threshold was chosen by measurement: raising
it to 0.8 lowers accuracy on real requests by 0.6% while catching few extra vague requests
("help me with my homework" still reaches an adapter).

## Serving

The gateway keeps one base model (bfloat16 on CPU, ~1 GB) in memory with the champion version of
each adapter on top, and follows the `champion` aliases in the MLflow registry.

| Endpoint | |
|---|---|
| `POST /chat` | route and answer: `{"message": "...", "adapter": null}` (`adapter` can force a task or `"base"`) |
| `POST /feedback` | `{"request_id": "...", "rating": "up" \| "down", "correction": "..."}` |
| `GET /models` | live router and adapter versions |
| `POST /admin/reload` | hot-swap to the registry's current champions (`X-Admin-Token` header) |
| `POST /admin/rollback` | `{"model": "sql"}`: switch back to the previous version |
| `GET /ready`, `/metrics` | readiness (models, MLflow, database) and Prometheus metrics |

A hot-swap loads the new version next to the old one and switches traffic before unloading the
old one, so the gateway never restarts. Every request is logged to Postgres with the adapter
version, router version, routing confidence, latency and feedback; these logs feed monitoring.

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "A tray holds 12 muffins. How many muffins are on 7 trays?"}'
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python tasks.py install
python tasks.py test
python tasks.py up
python tasks.py data            # build datasets and register them in MLflow
python tasks.py train           # train LoRA adapters and register them in MLflow
python tasks.py evaluate        # evaluate newest versions and run the promotion gate
python tasks.py router          # train and register the request router
```

| Service | URL |
|---|---|
| Gateway | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

## Structure

```
configs/       model, adapter and monitoring config
src/adaptos/   data, training, evaluation, registry, serving, monitoring, retraining
docker/        Dockerfiles
infra/         Postgres, Prometheus, Grafana setup
tests/
```

## Roadmap

- [x] Project setup, Docker stack, CI
- [x] Data pipeline
- [x] Adapter training + MLflow registry
- [x] Evaluation and promotion gate
- [x] Router
- [x] Multi-adapter serving
- [ ] Monitoring and drift detection
- [ ] Automatic retraining
