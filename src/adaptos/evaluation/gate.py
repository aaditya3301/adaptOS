"""Champion/challenger promotion gate (pure logic, no I/O)."""

from __future__ import annotations

from dataclasses import dataclass

from adaptos.config import EvaluationConfig


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reason: str


def decide(
    cfg: EvaluationConfig,
    candidate: dict[str, float],
    champion: dict[str, float] | None,
) -> GateDecision:
    """Decide whether a candidate replaces the champion.

    ``candidate`` / ``champion`` map split name ('golden', 'drift_eval') to the primary metric.
    Rules, in order:
      1. golden score must reach the absolute floor ``min_score``
      2. with no champion yet, passing the floor is enough
      3. golden score may not regress by more than ``max_regression``
      4. it must improve golden OR drift_eval by at least ``promotion_min_delta``
    """
    m = cfg.primary_metric
    golden = candidate["golden"]
    if golden < cfg.min_score:
        return GateDecision(False, f"golden {m} {golden:.3f} is below the minimum {cfg.min_score}")
    if champion is None:
        return GateDecision(True, f"first version: golden {m} {golden:.3f} >= {cfg.min_score}")

    champ_golden = champion["golden"]
    if golden < champ_golden - cfg.max_regression:
        return GateDecision(
            False,
            f"golden {m} regressed {champ_golden:.3f} -> {golden:.3f} "
            f"(more than the allowed {cfg.max_regression})",
        )
    gains = []
    for split in ("golden", "drift_eval"):
        if split in candidate and split in champion:
            delta = candidate[split] - champion[split]
            if delta >= cfg.promotion_min_delta:
                gains.append(f"{split} {champion[split]:.3f} -> {candidate[split]:.3f}")
    if gains:
        return GateDecision(True, "improves " + "; ".join(gains))
    return GateDecision(
        False, f"no {m} improvement of at least {cfg.promotion_min_delta} over the champion"
    )


# ------------------------------------------------------------------ router (classifier) gate
@dataclass(frozen=True)
class RouterGateConfig:
    """Thresholds for the router's champion/challenger gate (configs/new_batch.yaml)."""

    primary_metric: str = "macro_f1"
    min_score: float = 0.95
    max_regression: float = 0.005
    min_improvement: float = 0.01


@dataclass(frozen=True)
class RouterGateCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RouterGateDecision:
    eligible: bool  # True -> candidate may replace the champion
    reason: str
    checks: tuple[RouterGateCheck, ...]


def decide_router(
    cfg: RouterGateConfig,
    candidate: dict[str, float],
    champion: dict[str, float],
) -> RouterGateDecision:
    """Champion/challenger decision for a retrained router.

    ``candidate`` / ``champion`` map split name to the primary metric:
      'original_test'  the router's original test set (guards against forgetting)
      'new_holdout'    the held-out part of the new batch (neither model trained on it)
    All three checks must pass:
      1. floor       candidate original_test >= ``min_score``
      2. no forget   candidate original_test >= champion original_test - ``max_regression``
      3. improves    candidate new_holdout   >= champion new_holdout + ``min_improvement``
    Otherwise the champion is kept.
    """
    m = cfg.primary_metric
    c_test, c_new = candidate["original_test"], candidate["new_holdout"]
    k_test, k_new = champion["original_test"], champion["new_holdout"]
    checks = (
        RouterGateCheck(
            "floor",
            c_test >= cfg.min_score,
            f"candidate original_test {m} {c_test:.4f} >= {cfg.min_score}",
        ),
        RouterGateCheck(
            "no_regression",
            c_test >= k_test - cfg.max_regression,
            f"candidate original_test {m} {c_test:.4f} >= champion {k_test:.4f} "
            f"- {cfg.max_regression}",
        ),
        RouterGateCheck(
            "improvement",
            c_new >= k_new + cfg.min_improvement,
            f"candidate new_holdout {m} {c_new:.4f} >= champion {k_new:.4f} "
            f"+ {cfg.min_improvement}",
        ),
    )
    failed = [c for c in checks if not c.passed]
    if not failed:
        return RouterGateDecision(
            True, f"eligible: new_holdout {m} {k_new:.4f} -> {c_new:.4f}, no regression", checks
        )
    return RouterGateDecision(
        False, "champion retained: failed " + ", ".join(c.name for c in failed), checks
    )
