# AdaptOS Architecture

## System overview

```mermaid
flowchart LR
    user([Client]) -->|POST /chat| gw

    subgraph gw[Gateway - FastAPI]
        router[Router<br/>MiniLM + logistic regression]
        engine[Inference engine<br/>Qwen2.5-0.5B bf16<br/>+ LoRA: sql / summarize / math]
        scorer[Online quality checks]
        monitor[Rolling-window monitor<br/>quality + feature drift]
        router --> engine --> scorer
    end

    gw -->|request log| pg[(Postgres)]
    monitor -->|reads windows| pg
    gw -->|/metrics| prom[Prometheus<br/>alert rules]
    prom --> graf[Grafana dashboard]

    subgraph mlflow[MLflow]
        track[Tracking<br/>runs, metrics, datasets]
        reg[Model registry<br/>champion / previous]
        art[(Artifacts)]
    end

    gw -->|loads champions| reg
    ctrl[Controller] -->|GET /monitoring| gw
    ctrl -->|launches| pipe[Retraining pipeline<br/>local CPU or AWS T4]
    pipe -->|train, evaluate, gate| mlflow
    pipe -->|corrections| pg
    ctrl -->|POST /admin/reload| gw
```

## MLOps lifecycle

```mermaid
flowchart LR
    data[Data pipeline<br/>pinned sources, cleaning,<br/>content-hash versions] --> train[Training<br/>LoRA on CPU / QLoRA on GPU]
    train --> register[Register version<br/>in MLflow]
    register --> eval[Evaluation<br/>candidate vs champion<br/>golden + drift sets]
    eval --> gate{Promotion<br/>gate}
    gate -->|pass| deploy[champion alias<br/>+ hot-swap]
    gate -->|fail| keep[keep champion]
    deploy --> mon[Monitoring<br/>quality + drift]
    mon -->|alert| retrain[Retraining<br/>warm start + new data<br/>+ rehearsal]
    retrain --> register
```

Every step logs to MLflow. Datasets are tagged with a content hash, and runs with their git commit, dataset version, base-model revision and trigger reason. Model versions carry their evaluation scores and gate decision.

## A request

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Router
    participant E as Engine
    participant DB as Postgres
    C->>G: POST /chat {message}
    G->>R: embed + classify
    R-->>G: adapter task, or base model (general or low confidence)
    G->>E: generate with the champion adapter (or the base model)
    E-->>G: answer
    G->>G: online quality checks
    G->>DB: log request, versions, route, quality
    G-->>C: answer, adapter@version, route, quality
    C->>G: POST /feedback {up or down, correction}
    G->>DB: store feedback (overrides quality, becomes training data)
```

## Self-healing loop

```mermaid
sequenceDiagram
    participant M as Monitor (gateway)
    participant Ctl as Controller
    participant P as Pipeline (CPU or AWS GPU)
    participant MF as MLflow
    participant G as Gateway
    M->>M: quality below minimum or drift above maximum: ALERT
    Ctl->>M: GET /monitoring
    Ctl->>MF: open retraining run (trigger reason)
    Ctl->>P: run pipeline
    P->>MF: train vN (warm start, new data + rehearsal)
    P->>MF: evaluate vN vs champion, gate
    alt gate passes
        P->>MF: champion = vN, previous = old
        Ctl->>G: POST /admin/reload
        G->>MF: download vN
        G->>G: load vN next to old, switch, unload old
        Note over M: window restarts on vN, its drift reference includes the new data
    else gate fails
        P->>MF: tag vN rejected (champion unchanged)
    end
```

## Model registry

| Registered model | Versions | Aliases |
|---|---|---|
| `adaptos-adapter-sql` | one per training run | `champion` (served), `previous` (rollback), `challenger` (during evaluation) |
| `adaptos-adapter-summarize` | | |
| `adaptos-adapter-math` | | |
| `adaptos-router` | one per router training run | `champion` |

Each adapter version stores the LoRA weights, `adaptos_info.json` (training parameters and metrics) and `drift_reference.json` (feature statistics of its training inputs, used by the drift monitor).

## Deployment

`docker compose up` runs five services with hard memory caps (about 1.5 GB used in total):

| Service | Role | Memory cap |
|---|---|---|
| `gateway` | FastAPI, models in memory, monitor loop | 2.5 GB |
| `mlflow` | tracking server, registry, artifact proxy | 512 MB |
| `postgres` | MLflow backend and request log | 256 MB |
| `prometheus` | metrics and alert rules | 256 MB |
| `grafana` | dashboard | 384 MB |

The controller and training run on the host, or on a temporary AWS GPU instance through `scripts/aws_gpu_run.sh`. That instance reaches MLflow and Postgres only through SSH reverse tunnels and is always terminated.
