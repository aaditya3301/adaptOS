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

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python tasks.py install
python tasks.py test
python tasks.py up
python tasks.py data            # build datasets and register them in MLflow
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
- [ ] Adapter training + MLflow registry
- [ ] Evaluation and promotion gate
- [ ] Router
- [ ] Multi-adapter serving
- [ ] Monitoring and drift detection
- [ ] Automatic retraining
