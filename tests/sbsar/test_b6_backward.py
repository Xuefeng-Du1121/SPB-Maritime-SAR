"""B6 backward relocation: with no flow, wind, leeway or diffusion and no individual separation, the remaining
targets are reseeded at the detection point (up to the position noise)."""
from types import SimpleNamespace

import numpy as np

from peva_sim.env import Config
from sbsar.belief.backward import BackwardReseedPF
from sbsar.belief.spb import IncidentModel


def _stub(seed, t):
    zero = lambda x, s: np.zeros(np.shape(x))  # noqa: E731
    return SimpleNamespace(cfg=Config(n_targets=3, coverage_mode="intensity"), belief_rng=np.random.default_rng(seed),
                           lkp_xy=np.zeros(2), delay_s=3600.0, flow=zero, wind=zero, t=t, coverage_update_enabled=True)


def test_reseed_collapses_on_detection_without_dynamics():
    m = IncidentModel(sigma0_m=3000.0, sigma_eps_m=0.0, sigma_b_mps=0.0, lam_mean=0.0, lam_sd=0.0, phi_sd_deg=0.0,
                      diffusion_m2s=0.0)
    env = _stub(0, 0.0)
    b = BackwardReseedPF(m)
    b.reset(env)
    far = np.array([[1e5, 1e5]])
    for k in range(3):  # three search steps far from everything (no information)
        env.t = 30.0 * (k + 1)
        b.update(env, far, far + 1.0, {})
    y = np.array([1200.0, -800.0])
    b.update(env, far, far + 1.0, {0: y})
    for g in (1, 2):
        x, w = b.position_samples(g)
        assert np.linalg.norm(w @ x - y) < 20.0
        assert np.sqrt(np.average(((x - w @ x) ** 2).sum(1), weights=w)) < 120.0
    assert b.groups[0][0].found[0] and not b.groups[0][0].found[1]
