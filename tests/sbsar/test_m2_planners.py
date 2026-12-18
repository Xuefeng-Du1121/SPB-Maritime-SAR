"""M2 gate (05 sec 5): paper-time planners ported verbatim; one episode each matches the paper's stored run.
Full run: scripts/m2_regression.py."""
import hashlib
import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("torch")
from sbsar.env_spb import SPBSearchEnv  # noqa: E402
from sbsar.policies import make_planner  # noqa: E402
from sbsar.validation import m1  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parents[2] / "src/sbsar/policies/paper_planners.py"
PAPER = pathlib.Path("/home/ubuntu-a/data/peva-phys-residual/runs/complete-paper-v4/eval")


def test_paper_planners_are_the_submitted_file():
    assert hashlib.sha256(SRC.read_bytes()).hexdigest().startswith("a9b11ab088850af2")


@pytest.fixture(scope="module")
def test_split():
    return m1.load("test")


def _run(pool, case, name, seed, expose=False):
    env = SPBSearchEnv(pool.field, case["origin_lonlat"], case["start_utc"], pool.cfg,
                       truth_diffusion_range=(.5, 4.), drift_error_bound_mps=.1, expose_confirmations=expose)
    obs, _ = env.reset(seed)
    pl = make_planner(name, pool.cfg)
    pl.reset(obs)
    while not env.done:
        obs, *_ = env.step(pl.act(obs, pool.cfg, None))
    return env, pl


@pytest.mark.parametrize("name", ["sector-search", "expanding-square", "aco-search", "pvf-greedy"])
def test_first_episode_matches_paper(test_split, name):
    pool, cases = test_split
    env, _ = _run(pool, cases[0], name, 820000)
    rec = json.loads((PAPER / f"test-{name}" / "episodes.jsonl").read_text().splitlines()[0])
    det = [float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)]
    assert rec["seed"] == 820000 and rec["detected_at"] == det


def test_confirmations_hidden_by_default(test_split):
    pool, cases = test_split
    env = SPBSearchEnv(pool.field, cases[0]["origin_lonlat"], cases[0]["start_utc"], pool.cfg)
    obs, _ = env.reset(820000)
    assert "confirmed_ids" not in obs


def test_relocating_sector_relocates(test_split):
    pool, cases = test_split
    env, pl = _run(pool, cases[0], "sector-search-reloc", 820000, expose=True)
    n_mid = int(env.found.sum()) - (1 if env.found.all() else 0)
    assert pl.relocations == min(n_mid, pool.cfg.n_targets - 1)