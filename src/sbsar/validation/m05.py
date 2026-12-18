"""M0.5 validation (01 sec 8.1): positive-detection update against exact solutions. Shared by tests and report."""
from __future__ import annotations

import numpy as np

from sbsar.belief.detection import update_positive
from sbsar.belief.nested import NestedBelief

# Linear-Gaussian settings (S, I, R), km^2 per axis, as in 01 sec 8.3b.
SETTINGS = [(22.5, 9.0, 0.0025), (22.5, 0.26, 0.0025), (4.0, 4.0, 0.01)]
# Acceptance thresholds, fixed before the first run.
CRITERIA = {
    "deploy": {"M": 32, "trials": 2000, "var_ratio_tol": 0.10, "z_var_tol": 0.10, "cover90_tol": 0.02},
    "large": {"M": 4096, "trials": 200, "var_ratio_tol": 0.02, "mean_err_rms_max": 0.05},
    "stacked_var_ratio_max": 0.90,
    "strip": {"M": 32, "trials": 400, "recomputed_mean_abs_err_max": 0.02, "stale_mean_abs_err_min": 0.05,
              "ess_frac_min": 0.2, "ess_ok_share_min": 0.90, "cover90_min": 0.80},
}
N_INNER = 64
Z90, CHI2_90_2D = 1.6448536269514722, 4.605170185988092


def _belief(rng, M, G, S, I, N=N_INNER):
    s = rng.normal(0.0, np.sqrt(S), (M, 1, 1, 2))
    return NestedBelief.from_samples(s + rng.normal(0.0, np.sqrt(I), (M, G, N, 2)))


def _wmoments(x, wt):
    m = wt @ x
    d = x - m
    return m, (wt[:, None] * d).T @ d


def linear_gaussian(scheme, S, I, R, M, trials, G=3, seed=0):
    """No negative evidence. Exact posterior of target 1 after target 0 is detected at y, per axis:
    mean k y, variance S + I - k S, with k = S / (S + I + R)."""
    rt, rb = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    k = S / (S + I + R)
    ve = S + I - k * S
    vr, me, zt = [], [], []
    for _ in range(trials):
        s = rt.normal(0, np.sqrt(S), 2)
        x0, x1 = s + rt.normal(0, np.sqrt(I), 2), s + rt.normal(0, np.sqrt(I), 2)
        y = x0 + rt.normal(0, np.sqrt(R), 2)
        b = _belief(rb, M, G, S, I)
        update_positive(b, 0, y, R, rb, scheme=scheme)
        x, wt, _ = b.particles(1)
        m, C = _wmoments(x, wt)
        v = np.diag(C)
        vr.append(v.mean() / ve)
        me.extend((m - k * y) / np.sqrt(ve))
        zt.extend((x1 - m) / np.sqrt(v))
    vr, me, zt = np.asarray(vr), np.asarray(me), np.asarray(zt)
    return {"scheme": scheme, "S": S, "I": I, "R": R, "M": M, "N": N_INNER, "trials": trials,
            "var_ratio_median": float(np.median(vr)), "mean_err_rms": float(np.sqrt(np.mean(me ** 2))),
            "z_var": float(zt.var()), "cover90": float(np.mean(np.abs(zt) <= Z90))}


class StripSweep:
    """Test coverage: every point with x-coordinate in (lo, hi) km was swept once with detection probability p."""

    def __init__(self, lo, hi, p):
        self.lo, self.hi, self.lm = lo, hi, np.log1p(-p)

    def inside(self, x):
        return (x[..., 0] > self.lo) & (x[..., 0] < self.hi)

    def log_miss(self, x):
        return np.where(self.inside(x), self.lm, 0.0)


def strip_negevidence(recompute, S=9.0, I=1.0, R=0.0025, p=0.85, strip=(1.0, 4.0), M=32, trials=400,
                      nref=200_000, seed=0):
    """Both targets swept by the strip and missed, then target 0 detected at y. Mass of target 1 in the strip, against
    a reference that samples (s, x0) from their exact Gaussian posterior given y and weights by both miss factors."""
    sw = StripSweep(*strip, p)
    rt, rb = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    T = S + I + R
    Ls = np.linalg.cholesky(np.array([[S - S * S / T, S - S * (S + I) / T],
                                      [S - S * (S + I) / T, (S + I) - (S + I) ** 2 / T]]))
    err, ess, cov = [], [], []
    for t in range(trials):
        while True:
            s = rt.normal(0, np.sqrt(S), 2)
            x0, x1 = s + rt.normal(0, np.sqrt(I), 2), s + rt.normal(0, np.sqrt(I), 2)
            if rt.random() < np.exp(sw.log_miss(x0) + sw.log_miss(x1)):
                break
        y = x0 + rt.normal(0, np.sqrt(R), 2)
        rr = np.random.default_rng(100_000 + t)
        u = rr.standard_normal((nref, 2, 2)) @ Ls.T
        sr, x0r = u[..., 0] + y * S / T, u[..., 1] + y * (S + I) / T
        x1r = sr + rr.normal(0, np.sqrt(I), (nref, 2))
        wr = np.exp(sw.log_miss(x0r) + sw.log_miss(x1r))
        mref = float(wr @ sw.inside(x1r)) / wr.sum()
        b = _belief(rb, M, 2, S, I)
        b.update_negative(sw)
        update_positive(b, 0, y, R, rb, scheme="A", recompute=recompute)
        x, wt, _ = b.particles(1)
        err.append(float(wt @ sw.inside(x)) - mref)
        ess.append(b.outer_ess() / M)
        m, C = _wmoments(x, wt)
        d = x1 - m
        cov.append(bool(d @ np.linalg.solve(C, d) <= CHI2_90_2D))
    err, ess = np.asarray(err), np.asarray(ess)
    return {"recompute": recompute, "M": M, "N": N_INNER, "trials": trials, "mean_err": float(err.mean()),
            "mean_abs_err": float(np.abs(err).mean()), "p95_abs_err": float(np.quantile(np.abs(err), 0.95)),
            "ess_median": float(np.median(ess)),
            "ess_ok_share": float(np.mean(ess > CRITERIA["strip"]["ess_frac_min"])), "cover90": float(np.mean(cov))}