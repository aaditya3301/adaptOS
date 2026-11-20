"""Router monitoring + retraining on a new labelled batch (MLOps assessment, tasks A-D).

    python -m adaptos.retraining.batch_retrain --round 1            # record decision only
    python -m adaptos.retraining.batch_retrain --round 1 --promote  # also promote if eligible

One round = one new incoming batch:

  A. Prepare data   download the pinned sources (configs/new_batch.yaml), validate required
                    columns, missing values, duplicate IDs/texts and overlap with the old
                    training data; take this round's disjoint batch; split train / holdout.
  B. Evaluate       load the champion router from the MLflow registry and score it on the new
                    batch (accuracy, precision, recall, F1, confusion matrix).
  C. Retrain        original training data + every batch received so far (train part only)
                    -> new candidate with the unchanged router pipeline (same embedder, same
                    logistic regression + C search). Saved separately, tracked in MLflow and
                    registered as a new version WITHOUT touching the champion alias.
  D. Quality gate   champion vs candidate on the held-out new data and the original test set
                    (macro-F1). The decision is always written to a JSON file, an audit log
                    and MLflow tags. Eligible -> 'challenger' alias; only with --promote does
                    it become 'champion' (the old one is kept as 'previous' for rollback).

Outputs per registered version N:
    reports/router_vN/*.json        validation, evaluations, gate decision, candidate weights
    docs/reports/router_vN.md       human-readable report
    docs/reports/README.md          index of every round
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from adaptos.config import REPO_ROOT, AppConfig, Settings, get_settings, load_config
from adaptos.evaluation.gate import RouterGateConfig, RouterGateDecision, decide_router
from adaptos.log import configure_logging, get_logger
from adaptos.provenance import git_commit
from adaptos.registry import adapters as registry
from adaptos.routing import OTHER, RouterModel, sentence_embedder
from adaptos.training.train_router import augment, build_dataset, fit_classifier, load_other_rows

logger = get_logger(__name__)

Rows = list[tuple[str, str]]  # [(text, label)]
LABELS = ["math", OTHER, "sql", "summarize"]  # router classes, sorted like sklearn's classes_


# =============================================================== config
def load_batch_config(path: Path | None = None) -> dict[str, Any]:
    path = path or REPO_ROOT / "configs" / "new_batch.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    """Normalised text used for duplicate / overlap checks."""
    return " ".join(text.lower().split())


# =============================================================== Task A: prepare new data
def download_source(src: dict[str, Any], raw_dir: Path, label: str) -> Path:
    """Fetch one pinned file of a Hugging Face dataset (cached after the first round)."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            src["hf_id"],
            src["file"],
            repo_type="dataset",
            revision=src["revision"],
            local_dir=str(raw_dir / label),
        )
    )


def read_table(path: Path):
    import pandas as pd

    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def to_request(label: str, row: dict[str, Any], instructions: Sequence[str]) -> str:
    """Turn a source row into the request text a user would send to the gateway.

    Formats match the existing training data, e.g. sql = '<schema>\\n\\nQuestion: <q>'.
    """
    if label == "math":
        return f"{str(row['Body']).strip()} {str(row['Question']).strip()}"
    if label == "sql":
        return f"{str(row['sql_context']).strip()}\n\nQuestion: {str(row['sql_prompt']).strip()}"
    if label == "summarize":
        dialogue = str(row["dialogue"]).replace("\r\n", "\n").strip()
        # deterministic choice of phrasing per example id
        h = int(hashlib.sha256(str(row["id"]).encode()).hexdigest(), 16)
        return f"{instructions[h % len(instructions)]}\n\n{dialogue}"
    return str(row["prompt"]).strip()


def validate_source(
    label: str,
    df,
    src: dict[str, Any],
    instructions: Sequence[str],
    known_texts: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate one source table and return its clean rows plus a validation report."""
    report: dict[str, Any] = {"source": src["hf_id"], "revision": src["revision"]}
    report["raw_rows"] = len(df)

    # 1. required columns
    missing_cols = [c for c in src["required_columns"] if c not in df.columns]
    report["required_columns"] = src["required_columns"]
    report["missing_columns"] = missing_cols
    if missing_cols:
        raise ValueError(f"{label}: source is missing required columns {missing_cols}")

    # 2. category filter (only 'other': drop requests that belong to an adapter)
    if src.get("exclude_categories"):
        before = len(df)
        df = df[~df["category"].isin(src["exclude_categories"])]
        report["excluded_by_category"] = before - len(df)

    # 3. missing values: null or blank in any required column
    req = df[src["required_columns"]]
    blank = req.isna().any(axis=1) | req.astype(str).apply(lambda s: s.str.strip() == "").any(
        axis=1
    )
    report["missing_values_per_column"] = {
        c: int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
        for c in src["required_columns"]
    }
    report["rows_with_missing_values"] = int(blank.sum())
    df = df[~blank]

    # 4. duplicate IDs
    id_col = src["id_column"]
    dup_ids = df[id_col].duplicated(keep="first")
    report["duplicate_ids"] = int(dup_ids.sum())
    df = df[~dup_ids]

    # 5. duplicate request texts + overlap with the router's existing data
    rows, seen = [], set()
    dup_text = overlap = 0
    for rec in df.to_dict("records"):
        text = to_request(label, rec, instructions)
        key = _norm(text)
        if key in seen:
            dup_text += 1
            continue
        if key in known_texts:
            overlap += 1
            continue
        seen.add(key)
        rows.append({"id": f"{label}-{rec[id_col]}", "text": text, "label": label})
    report["duplicate_texts"] = dup_text
    report["overlap_with_existing_data"] = overlap
    report["clean_rows"] = len(rows)
    return rows, report


def take_batch(
    pools: dict[str, list[dict[str, Any]]], round_no: int, per_class: int, seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Round r takes rows [(r-1)*n, r*n) of each shuffled pool, so batches never overlap."""
    batch = {}
    for label, pool in pools.items():
        order = sorted(pool, key=lambda r: r["id"])
        random.Random(f"{seed}-{label}").shuffle(order)
        start, end = (round_no - 1) * per_class, round_no * per_class
        if end > len(order):
            raise ValueError(f"{label}: only {len(order)} clean rows, round {round_no} needs {end}")
        batch[label] = order[start:end]
    return batch


def split_batch(batch: dict[str, list[dict[str, Any]]], holdout_fraction: float):
    """Stratified split: the same share of every label goes to the holdout."""
    train, holdout = [], []
    for rows in batch.values():
        k = round(len(rows) * holdout_fraction)
        holdout += rows[:k]
        train += rows[k:]
    return train, holdout


def prepare_data(
    cfg: dict[str, Any], round_no: int, known_texts: set[str]
) -> tuple[dict[str, Any], Rows, Rows, Rows]:
    """Task A. Returns (validation report, this batch, its train part, its holdout part)."""
    raw_dir = REPO_ROOT / cfg["raw_dir"]
    instructions = cfg["summarize_instructions"]
    b = cfg["batch"]
    pools, per_source = {}, {}
    for label, src in cfg["sources"].items():
        df = read_table(download_source(src, raw_dir, label))
        pools[label], per_source[label] = validate_source(label, df, src, instructions, known_texts)

    batch = take_batch(pools, round_no, b["per_class"], b["seed"])
    train, holdout = split_batch(batch, b["holdout_fraction"])
    as_rows = lambda rows: [(r["text"], r["label"]) for r in rows]  # noqa: E731
    all_rows = [r for rows in batch.values() for r in rows]
    report = {
        "round": round_no,
        "sources": per_source,
        "batch_size": len(all_rows),
        "target_distribution": dict(sorted(Counter(r["label"] for r in all_rows).items())),
        "train_size": len(train),
        "holdout_size": len(holdout),
        "holdout_distribution": dict(sorted(Counter(r["label"] for r in holdout).items())),
        "batch_ids_sha256": hashlib.sha256(
            "\n".join(sorted(r["id"] for r in all_rows)).encode()
        ).hexdigest()[:12],
    }
    return report, as_rows(all_rows), as_rows(train), as_rows(holdout)


# =============================================================== metrics
def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, Any]:
    """Accuracy, macro + per-class precision / recall / F1, and the confusion matrix."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = [lab for lab in LABELS if lab in set(y_true) | set(y_pred)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": {
            lab: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": {"labels": labels, "rows_true_cols_pred": cm.tolist()},
    }


def evaluate(router: RouterModel, x: np.ndarray, rows: Rows) -> dict[str, Any]:
    """Score a router on pre-computed embeddings (top label = predicted class)."""
    probs = router.probabilities_from_embeddings(x)
    pred = [router.labels[int(i)] for i in probs.argmax(axis=1)]
    out = classification_metrics([lab for _, lab in rows], pred)
    out["fallback_rate"] = float(
        np.mean([router.decide(p).reason == "low_confidence" for p in probs])
    )
    out["errors"] = [
        {"text": t[:200], "label": lab, "predicted": pr}
        for (t, lab), pr in zip(rows, pred, strict=True)
        if pr != lab
    ][:20]
    return out


# =============================================================== the round
def run_round(
    round_no: int,
    *,
    promote: bool = False,
    settings: Settings | None = None,
    app: AppConfig | None = None,
    batch_cfg: dict[str, Any] | None = None,
    embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    app = app or load_config(settings.config_dir)
    cfg = batch_cfg or load_batch_config()
    rc = app.router
    uri = settings.mlflow_tracking_uri
    gate_cfg = RouterGateConfig(**cfg["gate"])
    started = datetime.now(UTC)

    # ---------------------------------------------------------- Task A
    original, _versions = build_dataset(app, settings, load_other_rows(app))
    known = {_norm(t) for rows in original.values() for t, _ in rows}
    validation, batch, new_train, new_holdout = prepare_data(cfg, round_no, known)
    # every batch received so far is now labelled data we own: accumulate their train parts
    history_train: Rows = []
    for r in range(1, round_no):
        history_train += prepare_data(cfg, r, known)[2]
    logger.info(
        "Task A | round %d batch: %d rows %s | train %d / holdout %d | earlier batches %d",
        round_no, len(batch), validation["target_distribution"],
        len(new_train), len(new_holdout), len(history_train),
    )  # fmt: skip

    embed = embed_fn or sentence_embedder(rc.embedding_model, rc.embedding_revision)
    t0 = time.perf_counter()
    orig_train = augment(original["train"], rc.strip_instruction_prob, rc.other_dataset.seed)
    texts = {
        "orig_train": orig_train,
        "orig_eval": original["eval"],
        "original_test": original["test"],
        "history_train": history_train,
        "new_train": new_train,
        "new_holdout": new_holdout,
    }
    x = {k: embed([t for t, _ in v]) if v else np.zeros((0, 384)) for k, v in texts.items()}
    x["new_batch"] = embed([t for t, _ in batch])
    logger.info("embedded all splits in %.1fs", time.perf_counter() - t0)

    # ---------------------------------------------------------- Task B
    champ_mv = registry.get_alias_version(rc.registered_model, registry.CHAMPION, uri)
    if champ_mv is None:
        raise LookupError(f"'{rc.registered_model}' has no champion; run train_router first")
    champ_dir = registry.cached_download(
        settings.artifacts_dir / "registry_cache", rc.registered_model, champ_mv.version, uri
    )
    champion = RouterModel.load(champ_dir, embed_fn=embed)
    champion_eval = {
        "model_version": champ_mv.version,
        "new_batch": evaluate(champion, x["new_batch"], batch),
        "new_holdout": evaluate(champion, x["new_holdout"], new_holdout),
        "original_test": evaluate(champion, x["original_test"], original["test"]),
    }
    nb = champion_eval["new_batch"]
    logger.info(
        "Task B | champion v%s on new batch: acc %.3f | P %.3f R %.3f F1 %.3f",
        champ_mv.version, nb["accuracy"], nb["macro_precision"], nb["macro_recall"],
        nb["macro_f1"],
    )  # fmt: skip

    # ---------------------------------------------------------- Task C
    train_rows = orig_train + history_train + new_train
    x_train = np.vstack([x["orig_train"], x["history_train"], x["new_train"]])
    y_train = [lab for _, lab in train_rows]
    clf, best_c, c_scores = fit_classifier(
        x_train, y_train, x["orig_eval"], [lab for _, lab in original["eval"]]
    )
    candidate = RouterModel(
        labels=[str(c) for c in clf.classes_],
        coef=clf.coef_,
        intercept=clf.intercept_,
        embedding_model=rc.embedding_model,
        embedding_revision=rc.embedding_revision,
        threshold=rc.confidence_threshold,
        embed_fn=embed,
    )
    candidate_eval = {
        "new_batch": evaluate(candidate, x["new_batch"], batch),
        "new_holdout": evaluate(candidate, x["new_holdout"], new_holdout),
        "original_test": evaluate(candidate, x["original_test"], original["test"]),
    }
    data_version = hashlib.sha256(json.dumps(sorted(train_rows)).encode()).hexdigest()[:12]
    cand_dir = settings.artifacts_dir / "router_candidates" / f"round{round_no}-{data_version}"
    candidate.save(cand_dir)
    logger.info(
        "Task C | candidate trained on %d rows (%d new), C=%s, saved to %s",
        len(train_rows), len(history_train) + len(new_train), best_c, cand_dir,
    )  # fmt: skip

    # ---------------------------------------------------------- Task D
    m = gate_cfg.primary_metric
    decision: RouterGateDecision = decide_router(
        gate_cfg,
        candidate={s: candidate_eval[s][m] for s in ("original_test", "new_holdout")},
        champion={s: champion_eval[s][m] for s in ("original_test", "new_holdout")},
    )

    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(f"{app.mlflow.experiment_prefix}-router")
    with mlflow.start_run(run_name=f"router-retrain-round{round_no}") as run:
        mlflow.set_tags(
            {
                "stage": "router_retraining",
                "round": round_no,
                "champion_version": champ_mv.version,
                "router_dataset_version": data_version,
                "new_batch_ids": validation["batch_ids_sha256"],
                "git_commit": git_commit(),
                "gate_decision": "eligible" if decision.eligible else "rejected",
            }
        )
        mlflow.log_params(
            {
                "embedding_model": rc.embedding_model,
                "classifier": "logistic_regression",
                "C": best_c,
                "n_train_total": len(train_rows),
                "n_train_original": len(orig_train),
                "n_train_new": len(history_train) + len(new_train),
                "n_new_holdout": len(new_holdout),
                "gate_metric": m,
                **{f"source_{k}": v["hf_id"] for k, v in cfg["sources"].items()},
            }
        )
        metrics = {}
        for who, ev in (("champion", champion_eval), ("candidate", candidate_eval)):
            for split in ("new_batch", "new_holdout", "original_test"):
                for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                    metrics[f"{who}/{split}/{k}"] = ev[split][k]
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(cand_dir), artifact_path="router")

        registry.ensure_registered_model(
            rc.registered_model,
            description="Request router: sentence embedding + logistic regression",
            tracking_uri=uri,
        )
        cand_test = candidate_eval["original_test"]
        mv = registry.register_adapter_version(
            rc.registered_model,
            run_id=run.info.run_id,
            source_uri=mlflow.get_artifact_uri("router"),
            tags={
                "router_dataset_version": data_version,
                "test_accuracy": f"{cand_test['accuracy']:.4f}",
                "test_macro_f1": f"{cand_test['macro_f1']:.4f}",
                "new_holdout_macro_f1": f"{candidate_eval['new_holdout']['macro_f1']:.4f}",
                "retrain_round": round_no,
                "embedding_model": rc.embedding_model,
            },
            description=f"retraining round {round_no}: {len(train_rows)} training rows",
            tracking_uri=uri,
        )
        version = mv.version

        # Record the decision FIRST; only then (maybe) move aliases.
        if decision.eligible and promote:
            old = registry.promote(rc.registered_model, version, uri)
            registry.delete_alias(rc.registered_model, registry.CHALLENGER, uri)
            action = f"promoted to champion (v{old} kept as 'previous' for rollback)"
        elif decision.eligible:
            registry.set_alias(rc.registered_model, registry.CHALLENGER, version, uri)
            action = "marked eligible ('challenger' alias); champion unchanged"
        else:
            action = f"champion v{champ_mv.version} retained"
        registry.tag_version(
            rc.registered_model,
            version,
            {
                "gate_decision": "eligible" if decision.eligible else "rejected",
                "gate_reason": decision.reason,
                "gate_action": action,
            },
            uri,
        )
        mlflow.set_tags({"registered_version": version, "gate_action": action})

        gate_record = {
            "round": round_no,
            "timestamp": started.isoformat(timespec="seconds"),
            "champion_version": champ_mv.version,
            "candidate_version": version,
            "primary_metric": m,
            "thresholds": asdict(gate_cfg),
            "champion": {s: champion_eval[s][m] for s in ("original_test", "new_holdout")},
            "candidate": {s: candidate_eval[s][m] for s in ("original_test", "new_holdout")},
            "checks": [asdict(c) for c in decision.checks],
            "eligible": decision.eligible,
            "reason": decision.reason,
            "promote_flag": promote,
            "action": action,
            "mlflow_run_id": run.info.run_id,
        }
        training = {
            "mlflow_run_id": run.info.run_id,
            "mlflow_experiment": f"{app.mlflow.experiment_prefix}-router",
            "registered_model": rc.registered_model,
            "registered_version": version,
            "candidate_dir": cand_dir.relative_to(REPO_ROOT).as_posix(),
            "router_dataset_version": data_version,
            "n_train_original": len(orig_train),
            "n_train_earlier_batches": len(history_train),
            "n_train_this_batch": len(new_train),
            "n_train_total": len(train_rows),
            "train_distribution": dict(sorted(Counter(y_train).items())),
            "best_C": best_c,
            "c_scores_on_original_eval": {str(k): v for k, v in c_scores.items()},
        }
        out = write_reports(
            cfg, version, validation, champion_eval, candidate_eval, training, gate_record,
            cand_dir,
        )  # fmt: skip
        mlflow.log_artifacts(str(out), artifact_path="report")

    logger.info(
        "Task D | v%s vs champion v%s: %s -> %s",
        version, champ_mv.version, decision.reason, action,
    )  # fmt: skip
    return gate_record


# =============================================================== reports
def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def write_reports(
    cfg: dict[str, Any],
    version: str,
    validation: dict[str, Any],
    champion_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    training: dict[str, Any],
    gate: dict[str, Any],
    cand_dir: Path,
) -> Path:
    out = REPO_ROOT / cfg["reports_dir"] / f"router_v{version}"
    out.mkdir(parents=True, exist_ok=True)
    _dump(out / "01_data_validation.json", validation)
    _dump(out / "02_champion_evaluation.json", champion_eval)
    _dump(out / "03_candidate_training.json", training)
    _dump(out / "03_candidate_evaluation.json", candidate_eval)
    _dump(out / "04_gate_decision.json", gate)
    shutil.copy(cand_dir / "router.json", out / "candidate_router.json")
    with (REPO_ROOT / cfg["reports_dir"] / "gate_decisions.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(gate) + "\n")  # append-only audit log of every decision

    docs = REPO_ROOT / cfg["docs_dir"]
    docs.mkdir(parents=True, exist_ok=True)
    (docs / f"router_v{version}.md").write_text(
        render_markdown(cfg, version, validation, champion_eval, candidate_eval, training, gate),
        encoding="utf-8",
    )
    write_index(cfg)
    return out


def _pct(v: float) -> str:
    return f"{v:.4f}"


def _metrics_row(name: str, ev: dict[str, Any]) -> str:
    return (
        f"| {name} | {ev['n']} | {_pct(ev['accuracy'])} | {_pct(ev['macro_precision'])} | "
        f"{_pct(ev['macro_recall'])} | {_pct(ev['macro_f1'])} |"
    )


def _per_class(ev: dict[str, Any]) -> list[str]:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab, v in ev["per_class"].items():
        lines.append(
            f"| {lab} | {_pct(v['precision'])} | {_pct(v['recall'])} | {_pct(v['f1'])} "
            f"| {v['support']} |"
        )
    return lines


def _confusion(ev: dict[str, Any]) -> list[str]:
    cm = ev["confusion_matrix"]
    labs = cm["labels"]
    lines = ["| true \\ predicted | " + " | ".join(labs) + " |", "|---" * (len(labs) + 1) + "|"]
    for lab, row in zip(labs, cm["rows_true_cols_pred"], strict=True):
        lines.append(f"| **{lab}** | " + " | ".join(str(v) for v in row) + " |")
    return lines


def render_markdown(
    cfg: dict[str, Any],
    version: str,
    validation: dict[str, Any],
    champion_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    training: dict[str, Any],
    gate: dict[str, Any],
) -> str:
    r = validation["round"]
    cv = gate["champion_version"]
    hdr = "| Split | n | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |"
    sep = "|---|---|---|---|---|---|"
    L = [
        f"# Router v{version}: retraining round {r}",
        "",
        f"- **Date:** {gate['timestamp']}",
        f"- **Champion before this round:** v{cv}",
        f"- **Candidate:** v{version} (`{training['registered_model']}`)",
        f"- **Gate decision:** {'ELIGIBLE' if gate['eligible'] else 'REJECTED'} ({gate['reason']})",
        f"- **Action taken:** {gate['action']}",
        f"- **MLflow run:** `{training['mlflow_run_id']}` "
        f"(experiment `{training['mlflow_experiment']}`)",
        f"- **Evidence:** [`reports/router_v{version}/`](../../reports/router_v{version}/)",
        "",
        "Workflow and metric choice: [ASSESSMENT_REPORT.md](../ASSESSMENT_REPORT.md).",
        "",
        "## Task A: new data batch",
        "",
        f"Batch {r} takes {cfg['batch']['per_class']} new requests per label from sources the "
        "router was never trained on. Each batch is disjoint from earlier ones.",
        "",
        "| Label | Source | Raw rows | Excluded category | Missing values | Duplicate IDs "
        "| Duplicate texts | Overlap with old data | Clean pool |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lab, s in validation["sources"].items():
        L.append(
            f"| {lab} | `{s['source']}` | {s['raw_rows']} | {s.get('excluded_by_category', 0)} "
            f"| {s['rows_with_missing_values']} "
            f"| {s['duplicate_ids']} | {s['duplicate_texts']} "
            f"| {s['overlap_with_existing_data']} | {s['clean_rows']} |"
        )
    L += [
        "",
        "Required columns were present in every source "
        "(`missing_columns` is empty in `01_data_validation.json`).",
        "",
        f"- **Batch size:** {validation['batch_size']} "
        f"(train {validation['train_size']} / held out {validation['holdout_size']})",
        "- **Target distribution:** "
        + ", ".join(f"{k} {v}" for k, v in validation["target_distribution"].items()),
        "",
        f"## Task B: champion v{cv} on the new batch",
        "",
        hdr,
        sep,
        _metrics_row("new batch (all)", champion_eval["new_batch"]),
        _metrics_row("new batch holdout", champion_eval["new_holdout"]),
        _metrics_row("original test set", champion_eval["original_test"]),
        "",
        "Per class on the new batch:",
        "",
        *_per_class(champion_eval["new_batch"]),
        "",
        "Confusion matrix on the new batch:",
        "",
        *_confusion(champion_eval["new_batch"]),
        "",
    ]
    errs = champion_eval["new_batch"]["errors"]
    if errs:
        L += ["Sample misrouted requests:", ""]
        for e in errs[:5]:
            snippet = e["text"][:110].replace("\n", " ").replace("|", "/")
            L.append(f"- `{e['label']}` → `{e['predicted']}`: {snippet}…")
        L.append("")
    L += [
        f"## Task C: candidate v{version}",
        "",
        "Same pipeline as the original router: MiniLM embeddings, logistic regression with "
        "balanced class weights, C chosen on the original eval split.",
        "",
        "| Training data | Rows |",
        "|---|---|",
        f"| original router training set | {training['n_train_original']} |",
        f"| earlier new batches (train part) | {training['n_train_earlier_batches']} |",
        f"| this batch (train part) | {training['n_train_this_batch']} |",
        f"| **total** | **{training['n_train_total']}** |",
        "",
        f"- Chosen C: {training['best_C']}",
        f"- Candidate artifact: `{training['candidate_dir']}/router.json` (copy in "
        f"`reports/router_v{version}/candidate_router.json`)",
        f"- Registered as `{training['registered_model']}` v{version}, "
        f"dataset version `{training['router_dataset_version']}`",
        "",
        hdr,
        sep,
        _metrics_row("new batch holdout", candidate_eval["new_holdout"]),
        _metrics_row("original test set", candidate_eval["original_test"]),
        "",
        "## Task D: quality gate",
        "",
        f"Primary metric: **{gate['primary_metric']}**.",
        "",
        f"| Split | Champion v{cv} | Candidate v{version} | Δ |",
        "|---|---|---|---|",
    ]
    for s in ("new_holdout", "original_test"):
        a, b = gate["champion"][s], gate["candidate"][s]
        L.append(f"| {s} | {_pct(a)} | {_pct(b)} | {b - a:+.4f} |")
    L += ["", "| Check | Result | Rule |", "|---|---|---|"]
    for c in gate["checks"]:
        L.append(f"| {c['name']} | {'pass' if c['passed'] else 'FAIL'} | {c['detail']} |")
    L += [
        "",
        f"**Decision:** {gate['reason']}.",
        "",
        f"**Action:** {gate['action']}. The decision is recorded in "
        f"`reports/router_v{version}/04_gate_decision.json`, appended to "
        "`reports/gate_decisions.jsonl`, and stored as tags on the MLflow model version "
        "before any alias is moved.",
        "",
    ]
    return "\n".join(L)


def write_index(cfg: dict[str, Any]) -> None:
    """docs/reports/README.md: one row per round, rebuilt from the JSON evidence."""
    root = REPO_ROOT / cfg["reports_dir"]
    rows = []
    for d in sorted(root.glob("router_v*"), key=lambda p: int(p.name.removeprefix("router_v"))):
        g = json.loads((d / "04_gate_decision.json").read_text(encoding="utf-8"))
        rows.append(
            f"| {g['round']} | [v{g['candidate_version']}](router_v{g['candidate_version']}.md) "
            f"| v{g['champion_version']} | {g['champion']['new_holdout']:.4f} → "
            f"{g['candidate']['new_holdout']:.4f} | {g['champion']['original_test']:.4f} → "
            f"{g['candidate']['original_test']:.4f} | "
            f"{'eligible' if g['eligible'] else 'rejected'} | {g['action']} |"
        )
    text = "\n".join(
        [
            "# Router retraining reports",
            "",
            "One report per retraining round (newest last). Macro-F1, champion → candidate.",
            "",
            "| Round | Candidate | Champion | New holdout | Original test | Gate | Action |",
            "|---|---|---|---|---|---|---|",
            *rows,
            "",
        ]
    )
    (REPO_ROOT / cfg["docs_dir"] / "README.md").write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    p = argparse.ArgumentParser(description="Evaluate, retrain and gate the router on a new batch")
    p.add_argument("--round", type=int, required=True, help="batch number (1, 2, ...)")
    p.add_argument(
        "--promote", action="store_true", help="promote the candidate if the gate passes"
    )
    args = p.parse_args(argv)
    run_round(args.round, promote=args.promote, settings=settings)


if __name__ == "__main__":
    main()
