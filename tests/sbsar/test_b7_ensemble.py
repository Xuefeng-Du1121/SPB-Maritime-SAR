"""B7 multi-product ensemble on Tier R: equal budget, product weights stay a distribution, identical products are
not separated by evidence that touches neither."""
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("torch")
from peva_sim.env import Config  # noqa: E402
from sbsar.belief.ensemble import EnsembleMixPF  # noqa: E402
from sbsar.belief.spb import IncidentModel  # noqa: E402
from sbsar.tier_r import SurfaceField, TierREnv  # noqa: E402
from test_tier_r import _episode  # noqa: E402

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0/raw/forcing")
INV = pathlib.Path(__file__).resolve().parents[2] / "configs/formal-ocean-forcing-inventory-v1.json"


@pytest.fixture(scope="module")
def fields():
    cur = SurfaceField(G0 / "multiobs_gom_2012-07-15_2012-10-25.nc", "uo", "vo")
    wind = SurfaceField(G0 / "wind_l4_gom_2012-07-15_2012-10-25.nc", "eastward_wind", "northward_wind")
    glorys = SurfaceField(G0 / "glorys12_gom_2012.nc", "uo", "vo")
    return cur, wind, glorys


def _env(fields, alt):
    cur, wind, glorys = fields
    cfg = Config(**json.loads(INV.read_text())["config"])
    alts = [(cur, 0.0)] if alt == "same" else [(glorys, -43200.0)]
    return TierREnv(cur, wind, _episode(), cfg, belief=EnsembleMixPF(IncidentModel(lam_mean=0.0), diffusion_m2s=3000.0),
                    alt_currents=alts)


def test_budget_and_far_sweeps_keep_equal_weights(fields):
    env = _env(fields, "same")
    env.reset(0)
    for g in range(3):
        x, w = env.belief.pvf_particles(env, g)
        assert x.shape == (2048, 2) and np.isclose(w.sum(), 1.0)
    for _ in range(3):
        env.belief.update(env, np.array([[1e7, 1e7]]), np.array([[1e7 + 1, 1e7]]), {})
    assert np.allclose(env.belief.groups[0][0].W, 0.5)


def test_runs_with_glorys_as_second_product(fields):
    env = _env(fields, "glorys")
    obs, _ = env.reset(1)
    for _ in range(10):
        obs, *_ = env.step(np.zeros((env.cfg.n_uavs, 2)))
    W = env.belief.groups[0][0].W
    assert np.isclose(W.sum(), 1.0) and (W > 0).all() and np.isfinite(env.pvf()).all()
