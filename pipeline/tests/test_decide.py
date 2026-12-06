"""Decision layer checks on hand-built rows (no database): realized cost, cutoff search vs. brute force, calibration
and the expected-cost rule."""
import itertools

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from credguard import decide as D

COSTS = {"F": 10.0, "f": 1.0, "s": 0.5}


def test_realized_cost_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0])
    amt = np.array([100.0, 200.0, 300.0, 5.0, 5.0, 5.0])
    action = np.array([D.APPROVE, D.STEP_UP, D.DECLINE, D.APPROVE, D.STEP_UP, D.DECLINE])
    # loss: 100 approved + 0.5 * 200 stepped up; friction: one genuine decline (10) + one genuine step-up (1)
    assert D.realized_cost(y, amt, action, COSTS) == (200.0, 11.0)


def test_search_cutoffs_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.1).astype(int)
    amt = rng.lognormal(3, 1, n)
    score = np.round(np.clip(y * 0.4 + rng.random(n) * 0.6, 0, 1), 2)  # rounded: ties on purpose
    best = D.search_cutoffs(y, amt, score, COSTS)
    cuts = np.append(np.unique(score), np.inf)
    brute = min(sum(D.realized_cost(y, amt, D.tier_actions(score, a, b), COSTS))
                for a, b in itertools.product(cuts, cuts) if a <= b)
    assert best["cost"] == pytest.approx(brute)
    assert sum(D.realized_cost(y, amt, D.tier_actions(score, best["t1"], best["t2"]), COSTS)) == pytest.approx(brute)
    single = min(sum(D.realized_cost(y, amt, D.tier_actions(score, t, t), COSTS)) for t in cuts)
    assert best["threshold_cost"] == pytest.approx(single)


def test_calibration_matches_isotonic():
    rng = np.random.default_rng(1)
    score = rng.random(500)
    y = (rng.random(500) < score ** 3).astype(int)
    cal = D.fit_calibration(score, y)
    new = np.linspace(-0.5, 1.5, 50)  # includes out-of-range scores (clipped)
    iso = IsotonicRegression(out_of_bounds="clip").fit(score, y)
    assert np.allclose(D.calibrate(new, cal), iso.predict(new))


def test_expected_cost_rule():
    p = np.array([0.0, 1.0, 0.05, 0.05])
    amt = np.array([1000.0, 50.0, 1000.0, 5.0])
    # p=0: approve; p=1: decline (0 < 25); p=.05 on $1000: step-up 0.95*2+0.05*1000*0.1 = 6.9 beats 50 and 23.75;
    # p=.05 on $5: approve 0.25 beats 1.925 and 23.75
    assert D.expected_cost_actions(p, amt).tolist() == [D.APPROVE, D.DECLINE, D.STEP_UP, D.APPROVE]


def test_unknown_policy_kind():
    policy = {"cutoffs": {"m": {}}}
    with pytest.raises(ValueError):
        D.actions(policy, "m", "nope", np.zeros(1), np.zeros(1))
