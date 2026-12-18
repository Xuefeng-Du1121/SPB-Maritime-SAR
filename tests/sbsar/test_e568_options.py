"""E5/E6/E8 switches (02 sec 6.5): defaults leave every earlier result unchanged; the switches do what they say."""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("torch")
from sbsar import tier_s  # noqa: E402
from sbsar.belief.spb import IncidentModel, NestedPF  # noqa: E402
from sbsar.policies import make_planner  # noqa: E402

DELAY = 6 * 3600.0


@pytest.fixture(scope="module")
def data():
    return tier_s.load()


def _run(data, belief, steps=40, seed=5, **kw):
    pool, wind, rows = data
    row = rows[3]
    env = tier_s.TierSEnv(pool.field, wind, row["origin_lonlat"], row["start_utc"], DELAY, pool.cfg,
                          belief=belief, **kw)
    obs, _ = env.reset(seed)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    trace = []
    for _ in range(steps):
        obs, *_ = env.step(pl.act(obs, env.cfg))
        trace.append(np.asarray(obs["value_density"]).copy())
        if env.done:
            break
    return env, np.array(trace)


def test_defaults_are_bitwise_unchanged(data):
    a, ta = _run(data, NestedPF("shared", IncidentModel(), M=16, N=16, n_mh=2))
    b, tb = _run(data, NestedPF("shared", IncidentModel(), M=16, N=16, n_mh=2, rqmc=False),
                 report_drop=0.0, identity_known=True, truth_class=None, class_known=True)
    assert np.array_equal(ta, tb) and np.array_equal(a.found, b.found)


def test_truth_class_offset_moves_only_that_target(data):
    pool, wind, rows = data
    row = rows[3]
    tm = IncidentModel(sigma_nu=0.0, class_lam_offset=(0.0, 0.04))
    mk = lambda cls: tier_s.TierSEnv(pool.field, wind, row["origin_lonlat"], row["start_utc"], DELAY, pool.cfg,  # noqa: E731
                                     truth=tm, belief=NestedPF("fixed", IncidentModel(), n_flat=64), truth_class=cls,
                                     class_known=False)
    e0, e1 = mk([0, 0, 0]), mk([0, 0, 1])
    e0.reset(2)
    e1.reset(2)
    d = np.linalg.norm(e0.targets - e1.targets, axis=1)
    assert d[0] == 0 and d[1] == 0 and d[2] > 500.0
    assert (e1.target_class == 0).all()  # unknown to the belief


def test_rqmc_prior_has_the_right_moments():
    from types import SimpleNamespace
    from peva_sim.env import Config
    zero = lambda x, s: np.zeros(np.shape(x))  # noqa: E731
    m = IncidentModel(sigma_b_mps=0.0, lam_sd=0.0, phi_sd_deg=0.0, diffusion_m2s=0.0)
    env = SimpleNamespace(cfg=Config(n_targets=3), belief_rng=np.random.default_rng(0), lkp_xy=np.zeros(2),
                          delay_s=0.0, flow=zero, wind=zero, t=0.0, coverage_update_enabled=True)
    b = NestedPF("shared", m, M=64, N=32, rqmc=True)
    b.reset(env)
    x, w = b.position_samples(0)
    assert abs(np.sqrt(np.average((x ** 2).sum(1), weights=w) / 2) - np.hypot(2000, 500)) < 200
    f = NestedPF("fixed", m, n_flat=2048, rqmc=True)
    f.reset(env)
    x, w = f.position_samples(1)
    assert abs(x.std(0).mean() - np.hypot(2000, 500)) < 60


def test_report_drop_and_no_identity(data):
    env, _ = _run(data, NestedPF("shared", IncidentModel(), M=16, N=16, n_mh=2), steps=360, report_drop=1.0)
    assert env.found.any() and not env.belief_found  # every report lost: the belief never learns of a detection
    env, _ = _run(data, NestedPF("shared", IncidentModel(), M=16, N=16, n_mh=2), steps=360, identity_known=False)
    assert len(env.belief_found) == int(env.found.sum())  # each report assigned to one remaining target
