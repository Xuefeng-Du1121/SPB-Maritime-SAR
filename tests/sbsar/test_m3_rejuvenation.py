"""M3 v2: repeated negative evidence with outer resampling and MH rejuvenation keeps the posterior correct.

Static targets sharing an LKP error (no flow, wind, bias, leeway or diffusion); three strips swept once each with
detection probability P; exact reference by flat importance sampling of 4e5 joint samples. Thresholds fixed before
the first run: mean absolute error of the mass of target 0 in each strip <= 2 points, resampling in >= 80% of
trials. The first run used P = 0.5, which never triggered an outer resampling (the test was vacuous); P is now the
environment's p_d = 0.85; thresholds unchanged."""
from types import SimpleNamespace

import numpy as np

from peva_sim.env import Config
from sbsar.belief.spb import IncidentModel, NestedPF

STRIPS = [(1000.0, 4000.0), (-5000.0, -2000.0), (-1500.0, 500.0)]
P = 0.85
M0 = IncidentModel(sigma0_m=3000.0, sigma_eps_m=1000.0, sigma_b_mps=0.0, lam_sd=0.0, phi_sd_deg=0.0, diffusion_m2s=0.0)


class Strip:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def inside(self, x):
        return (x[..., 0] > self.lo) & (x[..., 0] < self.hi)

    def log_miss(self, x):
        return np.where(self.inside(x), np.log1p(-P), 0.0)


def _stub(seed):
    zero = lambda x, t: np.zeros(np.shape(x))  # noqa: E731
    return SimpleNamespace(cfg=Config(n_targets=3, coverage_mode="intensity"), belief_rng=np.random.default_rng(seed),
                           lkp_xy=np.zeros(2), delay_s=0.0, flow=zero, wind=zero, t=0.0, coverage_update_enabled=True)


def test_transfer_event_is_recorded_and_moves_remaining_means():
    m = IncidentModel(sigma0_m=3000.0, sigma_eps_m=100.0, sigma_b_mps=0.0, lam_sd=0.0, phi_sd_deg=0.0, diffusion_m2s=0.0)
    env = _stub(7)
    b = NestedPF("shared", m)
    b.reset(env)
    far = np.array([[1e7, 1e7]])
    y = np.array([2500.0, -1800.0])
    b.update(env, far, far + 1.0, {0: y})
    assert len(b.transfers) == 1 and set(b.transfers[0]["before"]) == {1, 2}
    for g in (1, 2):
        before, after = np.array(b.transfers[0]["before"][g]), np.array(b.transfers[0]["after"][g])
        assert np.linalg.norm(after - y) < 0.2 * np.linalg.norm(before - y)


def _reference(n=400_000, seed=1):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, M0.sigma0_m, (n, 1, 2))
    x = s + rng.normal(0, M0.sigma_eps_m, (n, 3, 2))
    lw = sum(Strip(*st).log_miss(x).sum(1) for st in STRIPS)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return np.array([w @ Strip(*st).inside(x[:, 0]) for st in STRIPS])


def test_resample_move_matches_exact_posterior():
    ref = _reference()
    err, resampled = [], 0
    for t in range(60):
        env = _stub(100 + t)
        b = NestedPF("shared", M0)
        b.reset(env)
        nb = b.groups[0][0]
        for st in STRIPS:
            nb.update_negative(Strip(*st))
            b._maintain(0, nb, env.belief_rng)
        resampled += b.n_outer_resample > 0
        x, w = b.position_samples(0)
        err.append([w @ Strip(*st).inside(x) for st in STRIPS] - ref)
    err = np.abs(np.array(err))
    assert resampled >= 0.8 * 60, resampled
    assert err.mean(0).max() <= 0.02, (err.mean(0), ref)
