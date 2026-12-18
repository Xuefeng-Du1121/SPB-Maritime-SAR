"""Tier R environment: replay, region, truth guard (01 sec 8.1)."""
import calendar
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("torch")
from peva_sim.env import Config  # noqa: E402
from sbsar.belief.spb import IncidentModel, NestedPF  # noqa: E402
from sbsar.tier_r import SurfaceField, TierREnv  # noqa: E402

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0/raw/forcing")
INV = pathlib.Path(__file__).resolve().parents[2] / "configs/formal-ocean-forcing-inventory-v1.json"


@pytest.fixture(scope="module")
def fields():
    return (SurfaceField(G0 / "multiobs_gom_2012-07-15_2012-10-25.nc", "uo", "vo"),
            SurfaceField(G0 / "wind_l4_gom_2012-07-15_2012-10-25.nc", "eastward_wind", "northward_wind"))


def _episode(delay_h=6):
    t0 = calendar.timegm((2012, 8, 1, 0, 0, 0))
    K = (delay_h + 3) * 4 + 1
    t = t0 + 900.0 * np.arange(K)
    lon = -87.5 + 0.002 * np.arange(K)
    lonlat = np.stack([np.stack([lon + 0.01 * g, np.full(K, 28.5 + 0.005 * g)], -1) for g in range(3)])
    return dict(t0_utc=t0, delay_s=delay_h * 3600.0, mu0_lonlat=[-87.49, 28.505], t_utc=t, lonlat=lonlat,
                oracle=dict(t_rel=t - (t0 + delay_h * 3600.0), b=np.zeros((K, 2)), x0_lonlat=lonlat[:, 0].mean(0)))


def _env(fields, belief):
    cfg = Config(**json.loads(INV.read_text())["config"])
    return TierREnv(*fields, _episode(), cfg, belief=belief)


def test_replay_matches_recorded_track(fields):
    env = _env(fields, NestedPF("fixed", IncidentModel()))
    env.reset(0)
    ep = _episode()
    assert np.allclose(env.targets, env.frame.project(ep["lonlat"][:, 24]), atol=1e-6)
    env.step(np.zeros((env.cfg.n_uavs, 2)))
    expect = env.frame.project(ep["lonlat"][:, 24]) * (1 - 30 / 900) + env.frame.project(ep["lonlat"][:, 25]) * (30 / 900)
    assert np.allclose(env.targets, expect, atol=1e-6)


def test_belief_cannot_read_recorded_tracks(fields):
    class Leaky(NestedPF):
        def reset(self, env):
            env.track_xy

    with pytest.raises(RuntimeError):
        _env(fields, Leaky("fixed", IncidentModel())).reset(0)


def test_class_offset_adds_leeway_to_that_class_only(fields):
    cfg = Config(**json.loads(INV.read_text())["config"])
    ep = dict(_episode(), target_class=[0, 1, 0])
    m = IncidentModel(sigma0_m=0.0, sigma_eps_m=0.0, lam_mean=0.0, lam_sd=0.0, phi_sd_deg=0.0, diffusion_m2s=0.0,
                      class_lam_offset=(0.0, 0.017))
    env = TierREnv(*fields, ep, cfg, belief=NestedPF("fixed", m))
    env.reset(0)
    x = [env.belief.pvf_particles(env, g)[0].mean(0) for g in range(3)]
    w = env.wind(np.array([x[0]]), -env.delay_s / 2)[0]
    expect = 0.017 * w * env.delay_s
    assert np.allclose(x[0], x[2], atol=1.0)
    assert np.linalg.norm((x[1] - x[0]) - expect) < 0.35 * np.linalg.norm(expect) + 50.0


def test_persistence_freezes_belief_flow_not_replay(fields):
    cfg = Config(**json.loads(INV.read_text())["config"])
    mk = lambda **kw: TierREnv(*fields, _episode(), cfg, belief=NestedPF("fixed", IncidentModel()), **kw)  # noqa: E731
    a, b, c = mk(), mk(forecast_lag_s=None), mk(forecast_lag_s=86400.0)
    assert np.array_equal(a.frame.project(a.lkp_lonlat), b.frame.project(b.lkp_lonlat))
    x = np.array([[20000.0, 20000.0]])
    assert np.array_equal(a.flow(x, 0.0), b.flow(x, 0.0))  # default path unchanged
    assert np.allclose(c.flow(x, 0.0), c.flow(x, 7200.0))  # frozen field
    ll = c.frame.inverse(x)
    assert np.allclose(c.flow(x, 0.0), c.current.query(c.t0_utc - 86400.0, ll[..., 1], ll[..., 0]))
    for e in (a, c):
        e.reset(0)
    assert np.allclose(a.frame.inverse(a.targets), c.frame.inverse(c.targets), atol=1e-9)  # truth = same recorded tracks


@pytest.mark.parametrize("mode", ["fixed", "shared", "oracle"])
def test_beliefs_run_on_replay(fields, mode):
    env = _env(fields, NestedPF(mode, IncidentModel(lam_mean=0.0), M=16, N=16, n_mh=2))
    obs, _ = env.reset(1)
    for _ in range(5):
        obs, *_ = env.step(np.zeros((env.cfg.n_uavs, 2)))
    assert np.isfinite(env.pvf()).all()
