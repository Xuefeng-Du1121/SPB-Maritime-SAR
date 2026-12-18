"""M3a: Tier S environment and nested-PF beliefs (01 sec 8.1)."""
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


def _env(data, belief, row=0, delay=DELAY, truth=IncidentModel()):
    pool, wind, rows = data
    return tier_s.make_env(pool, wind, rows[row], delay, belief, truth=truth)


def test_sampler_matches_oceanfield_away_from_land(data):
    pool, _, _ = data
    s = tier_s.FieldSampler(pool.field)
    rng = np.random.default_rng(0)
    t = pool.field.time[0] + rng.uniform(0, 20 * 86400, 2000)
    lat, lon = rng.uniform(26, 31, 2000), rng.uniform(124, 133, 2000)
    keep = []
    for i in range(len(t)):
        try:
            pool.field.query(t[i], lat[i], lon[i])
            keep.append(i)
        except ValueError:
            pass
    k = np.array(keep)
    assert len(k) > 500
    assert np.allclose(s.query(t[k], lat[k], lon[k]), pool.field.query(t[k], lat[k], lon[k]), rtol=0, atol=1e-12)


def test_truth_does_not_depend_on_the_belief(data):
    a = _env(data, NestedPF("fixed", IncidentModel()))
    b = _env(data, NestedPF("shared", IncidentModel()))
    a.reset(5)
    b.reset(5)
    assert np.array_equal(a.targets, b.targets) and np.array_equal(a._b_hist, b._b_hist)


def test_belief_cannot_read_truth(data):
    class Leaky(NestedPF):
        def reset(self, env):
            env.targets

    with pytest.raises(RuntimeError):
        _env(data, Leaky("fixed", IncidentModel())).reset(0)


@pytest.mark.parametrize("mode", ["fixed", "independent", "shared", "oracle"])
def test_equal_budget_and_unit_mass(data, mode):
    env = _env(data, NestedPF(mode, IncidentModel()))
    env.reset(1)
    for g in range(env.cfg.n_targets):
        x, w = env.belief.pvf_particles(env, g)
        assert x.shape == (2048, 2) and np.isclose(w.sum(), 1.0)


def test_noise_free_belief_follows_noise_free_truth(data):
    m = IncidentModel(sigma0_m=0, sigma_eps_m=0, sigma_b_mps=0, lam_sd=0, phi_sd_deg=0, diffusion_m2s=0)
    env = _env(data, NestedPF("fixed", m), truth=m)
    env.reset(2)
    x, _ = env.belief.pvf_particles(env, 0)
    assert np.abs(x - env.targets[0]).max() < 100.0  # RK2 600 s (belief) vs Euler 30 s (truth) over 6 h


def test_oracle_matches_truth_without_individual_noise(data):
    m = IncidentModel(sigma_eps_m=0, diffusion_m2s=0)
    env = _env(data, NestedPF("oracle", m), truth=m)
    env.reset(3)
    x, _ = env.belief.pvf_particles(env, 1)
    assert np.abs(x - env.targets[1]).max() < 100.0


def test_persistence_forecast_changes_belief_flow_not_truth(data):
    pool, wind, rows = data
    row = rows[4]
    kw = dict(truth=IncidentModel())
    a = tier_s.TierSEnv(pool.field, wind, row["origin_lonlat"], row["start_utc"], DELAY, pool.cfg,
                        belief=NestedPF("fixed", IncidentModel()), **kw)
    b = tier_s.TierSEnv(pool.field, wind, row["origin_lonlat"], row["start_utc"], DELAY, pool.cfg,
                        belief=NestedPF("fixed", IncidentModel()), forecast_lag_s=86400.0, **kw)
    a.reset(9)
    b.reset(9)
    assert np.abs(a.frame.inverse(a.targets) - b.frame.inverse(b.targets)).max() < 2e-4  # truth: same lon/lat
    x = np.array([[20000.0, 20000.0]])
    assert np.allclose(b.flow(x, 0.0), b.flow(x, 7200.0))  # frozen persistence field
    assert not np.allclose(b.flow(x, 0.0), b._truth_flow(x, 0.0))


@pytest.mark.parametrize("mode", ["independent", "shared"])
def test_short_search_runs(data, mode):
    env = _env(data, NestedPF(mode, IncidentModel()))
    obs, info = env.reset(4)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    for _ in range(40):
        obs, *_ = env.step(pl.act(obs, env.cfg))
        if env.done:
            break
    assert all(0 <= m <= 1 for nb, _ in env.belief.groups for m in nb.mu)
    assert np.isfinite(env.pvf()).all()
