"""Router champion/challenger gate (configs/new_batch.yaml)."""

from adaptos.evaluation.gate import RouterGateConfig, decide_router

CFG = RouterGateConfig(min_score=0.95, max_regression=0.005, min_improvement=0.01)
CHAMP = {"original_test": 0.990, "new_holdout": 0.900}


def test_candidate_that_improves_without_forgetting_is_eligible():
    d = decide_router(CFG, {"original_test": 0.988, "new_holdout": 0.950}, CHAMP)
    assert d.eligible
    assert all(c.passed for c in d.checks)


def test_too_small_improvement_keeps_champion():
    d = decide_router(CFG, {"original_test": 0.990, "new_holdout": 0.905}, CHAMP)
    assert not d.eligible
    assert "improvement" in d.reason


def test_forgetting_old_traffic_keeps_champion():
    d = decide_router(CFG, {"original_test": 0.980, "new_holdout": 0.990}, CHAMP)
    assert not d.eligible
    assert "no_regression" in d.reason


def test_floor_applies_even_when_champion_is_weak():
    weak = {"original_test": 0.900, "new_holdout": 0.500}
    d = decide_router(CFG, {"original_test": 0.940, "new_holdout": 0.800}, weak)
    assert not d.eligible
    assert "floor" in d.reason
