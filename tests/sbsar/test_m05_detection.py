"""M0.5 gate (05 sec 5): the positive-detection update must match exact solutions before M1 starts.
Thresholds are in sbsar.validation.m05.CRITERIA and were fixed before the first run."""
import numpy as np
import pytest

from sbsar.belief.detection import update_positive
from sbsar.belief.nested import SegmentSweep, segment_distance
from sbsar.validation import m05

D, L, ST = m05.CRITERIA["deploy"], m05.CRITERIA["large"], m05.CRITERIA["strip"]


@pytest.mark.parametrize("S,I,R", m05.SETTINGS)
def test_scheme_a_deployment(S, I, R):
    r = m05.linear_gaussian("A", S, I, R, M=D["M"], trials=D["trials"])
    assert abs(r["var_ratio_median"] - 1) <= D["var_ratio_tol"], r
    assert abs(r["z_var"] - 1) <= D["z_var_tol"], r
    assert abs(r["cover90"] - 0.90) <= D["cover90_tol"], r


@pytest.mark.parametrize("S,I,R", m05.SETTINGS)
def test_scheme_a_large_ensemble(S, I, R):
    r = m05.linear_gaussian("A", S, I, R, M=L["M"], trials=L["trials"])
    assert abs(r["var_ratio_median"] - 1) <= L["var_ratio_tol"], r
    assert r["mean_err_rms"] <= L["mean_err_rms_max"], r


@pytest.mark.parametrize("S,I,R", m05.SETTINGS)
def test_stacking_a_on_b_is_detected(S, I, R):
    r = m05.linear_gaussian("AB", S, I, R, M=D["M"], trials=D["trials"])
    assert r["var_ratio_median"] < m05.CRITERIA["stacked_var_ratio_max"], r


def test_shift_recomputes_negative_evidence():
    stale = m05.strip_negevidence(False, M=ST["M"], trials=ST["trials"])
    rec = m05.strip_negevidence(True, M=ST["M"], trials=ST["trials"])
    assert stale["mean_abs_err"] >= ST["stale_mean_abs_err_min"], stale
    assert rec["mean_abs_err"] <= ST["recomputed_mean_abs_err_max"], rec
    assert rec["ess_ok_share"] >= ST["ess_ok_share_min"], rec
    assert rec["cover90"] >= ST["cover90_min"], rec


def _run(seed):
    rng = np.random.default_rng(seed)
    b = m05._belief(rng, 32, 3, 9.0, 1.0)
    b.update_negative(m05.StripSweep(1.0, 4.0, 0.85))
    update_positive(b, 0, np.array([2.0, -1.0]), 0.0025, rng, scheme="A")
    return b


def test_deterministic_given_seed():
    a, c = _run(7), _run(7)
    assert np.array_equal(a.X, c.X) and np.array_equal(a.W, c.W) and np.array_equal(a.w, c.w)


def test_segment_distance_and_miss():
    a, b = np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]])
    p = np.array([[0.5, 0.3], [2.0, 0.0], [-1.0, 0.0]])
    assert np.allclose(segment_distance(p, a, b)[:, 0], [0.3, 1.0, 1.0])
    lm = SegmentSweep(a, b, p_d=0.85, r_s=0.5).log_miss(p)
    assert np.isclose(lm[0], np.log1p(-0.85 * (1 - 0.36))) and lm[1] == 0.0 and lm[2] == 0.0