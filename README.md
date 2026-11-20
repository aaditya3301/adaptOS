# AdaptOS

Self-evolving LoRA switchboard: one base LLM with task-specific LoRA adapters, a router that picks
the right adapter per request, and an MLOps loop that monitors answer quality and retrains an
adapter when it degrades.

**Pipeline:** fine-tuning → MLflow versioning → evaluation → deployment → monitoring → retraining

New here? Start with the plain-language [OVERVIEW.md](OVERVIEW.md). To show it by hand, follow
[docs/MANUAL_WALKTHROUGH.md](docs/MANUAL_WALKTHROUGH.md). To set it up on another laptop, see
[docs/SETUP_NEW_LAPTOP.md](docs/SETUP_NEW_LAPTOP.md).

```mermaid
flowchart LR
    data[Versioned data] --> train[LoRA training] --> reg[MLflow registry]
    reg --> eval[Evaluation + gate] -->|champion| gw[Gateway: router + adapters]
    gw --> mon[Quality + drift monitoring]
    mon -->|alert| retrain[Retraining] --> reg
```

## Stack

PEFT (LoRA / QLoRA) · Transformers · MLflow · FastAPI · Postgres · Prometheus · Grafana · Docker ·
GitHub Actions. Base model `Qwen/Qwen2.5-0.5B-Instruct`.

| Adapter | Dataset | Metric | Base model → adapter |
|---|---|---|---|
| `sql` | `b-mc2/sql-create-context` | execution match | 0.45 → 0.70 |
| `summarize` | `knkarthick/dialogsum` | ROUGE-L | 0.17 → 0.30 |
| `math` | `openai/gsm8k` | answer accuracy | 0.48 → 0.47 |

## The self-healing loop

When questions needing `COUNT`/`SUM` (never seen in training) reached the sql adapter, the monitor
raised an alert. The controller then retrained, evaluated, gated and hot-swapped a new version
without a restart:

| | Before (v1) | After automatic retraining |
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
python tasks.py train           # adapters -> MLflow registry
python tasks.py evaluate        # evaluation + promotion gate
python tasks.py router          # router -> MLflow registry
python scripts/demo.py          # guided end-to-end demo
```

| Service | URL |
|---|---|
| Gateway API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana (admin / admin) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

`python tasks.py` lists all tasks (`test`, `lint`, `controller`, `down`, ...).

## Structure

```
configs/       base model, adapters, router, monitoring, retraining
src/adaptos/   data, training, evaluation, registry, serving, monitoring, retraining
scripts/       demo, traffic simulator
docker/        Dockerfiles
infra/         Postgres, Prometheus (alert rules), Grafana (dashboard)
tests/         offline tests (CI on every push)
```
