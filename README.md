# AdaptOS

Self-evolving LoRA switchboard: one base LLM with task-specific LoRA adapters, a router that picks
the right adapter per request, and an MLOps loop that monitors answer quality and retrains an
adapter when it degrades.

**Pipeline:** fine-tuning → MLflow versioning → evaluation → deployment → monitoring → retraining

```mermaid
flowchart LR
    data[Versioned data] --> train[LoRA / QLoRA training] --> reg[MLflow registry]
    reg --> eval[Evaluation + gate] -->|champion| gw[Gateway: router + adapters]
    gw --> mon[Quality + drift monitoring]
    mon -->|alert| retrain[Retraining] --> reg
```

## Stack

PEFT (LoRA / QLoRA) · Transformers · MLflow · FastAPI · Postgres · Prometheus · Grafana · Docker ·
GitHub Actions. Base model `Qwen/Qwen2.5-0.5B-Instruct`; serves on CPU, trains on CPU or a
temporary AWS GPU.

| Adapter | Dataset | Metric | Base model → adapter |
|---|---|---|---|
| `sql` | `b-mc2/sql-create-context` | execution match | 0.45 → 0.70 |
| `summarize` | `knkarthick/dialogsum` | ROUGE-L | 0.17 → 0.30 |
| `math` | `openai/gsm8k` | answer accuracy | 0.48 → 0.47 |

## The self-healing loop

When questions needing `COUNT`/`SUM` (never seen in training) reached the sql adapter, the monitor
raised an alert. The controller then retrained, evaluated, gated and hot-swapped a new version
without a restart:

| | Before (v1) | After automatic retraining (v3) |
|---|---|---|
| Golden / drift-slice execution match | 0.70 / 0.18 | **0.80 / 0.47** |
| Same traffic: quality / drift / monitor | 0.78 / 1.86 / ALERT | **0.95 / 0.74 / ok** |

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python tasks.py install
python tasks.py up              # Postgres, MLflow, gateway, Prometheus, Grafana
python tasks.py data            # versioned datasets -> MLflow
python tasks.py train           # adapters -> MLflow registry (or scripts/aws_gpu_run.sh on a GPU)
python tasks.py evaluate        # evaluation + promotion gate
python tasks.py router          # router -> MLflow registry
python scripts/demo.py          # guided end-to-end demo (add --executor aws to retrain on a GPU)
```

| Service | URL |
|---|---|
| Gateway API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana (admin / admin) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

`python tasks.py` lists all tasks (`test`, `lint`, `controller`, `down`, ...).

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, request flow, self-healing loop, registry, deployment
- [docs/REPORT.md](docs/REPORT.md): design, measurements and results for every stage, limitations

## Structure

```
configs/       base model, adapters, router, monitoring, retraining
src/adaptos/   data, training, evaluation, registry, serving, monitoring, retraining
scripts/       demo, traffic simulator, AWS GPU runner
docker/        Dockerfiles
infra/         Postgres, Prometheus (alert rules), Grafana (dashboard)
tests/         130 offline tests (CI on every push)
```
