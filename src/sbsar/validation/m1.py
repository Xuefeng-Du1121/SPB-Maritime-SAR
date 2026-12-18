"""M1 regression: OceanForcedSAR (upstream) and SPBSearchEnv(LegacyPF) driven in lockstep must agree bit for bit."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from peva_sim.classical_policies import make_policy
from peva_sim.evaluation_inventory import load_evaluation_cases
from peva_sim.ocean_forced_env import OceanForcedSAR
from peva_sim.ocean_training_pool import OceanTrainingPool
from peva_sim.protocol import file_sha
from sbsar.env_spb import SPBSearchEnv
from sbsar.policies import AnchorOnly

ROOT = Path(__file__).resolve().parents[3]
INV = ROOT / "configs/formal-ocean-forcing-inventory-v1.json"
SEED_BASE = 820000  # tools/eval_misspec.py: seed = 820000 + 1000 * case_index + repeat


def load(split):
    pool = OceanTrainingPool(INV)
    cases, _ = load_evaluation_cases(INV, None, split, pool.config_dict(), file_sha(Path(pool.field.path)))
    return pool, cases



def make(name, cfg):
    return AnchorOnly(cfg) if name == "anchor" else make_policy(name)


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)
    return a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b))


def lockstep(pool, case, ci, rep, policy_name):
    """One episode on both environments. Returns (first mismatch or None, steps, upstream episode record)."""
    torch.set_num_threads(1)
    cfg = pool.cfg
    kw = dict(truth_diffusion_range=(.5, 4.), drift_error_bound_mps=.1)
    up = OceanForcedSAR(pool.field, case["origin_lonlat"], case["start_utc"], cfg, **kw)
    new = SPBSearchEnv(pool.field, case["origin_lonlat"], case["start_utc"], cfg, **kw)
    seed = SEED_BASE + 1000 * ci + rep
    o1, i1 = up.reset(seed)
    o2, i2 = new.reset(seed)
    if not (_same(o1, o2) and _same(i1, i2)):
        return "reset", 0, None
    p1, p2 = make(policy_name, cfg), make(policy_name, cfg)
    p1.reset(o1)
    p2.reset(o2)
    steps = 0
    while not up.done:
        a1, a2 = p1.act(o1, cfg, None), p2.act(o2, cfg, None)
        if not _same(a1, a2):
            return f"action@{steps}", steps, None
        r1, r2 = up.step(a1), new.step(a2)
        steps += 1
        if not _same(r1, r2):
            return f"step@{steps}", steps, None
        if not (_same(up.particles, new.particles) and _same(up.weights, new.weights)
                and _same(up.targets, new.targets) and _same(up.contacts, new.contacts)):
            return f"state@{steps}", steps, None
        o1, o2 = r1[0], r2[0]
    if not new.done:
        return "done", steps, None
    det = np.where(up.found, up.detected_at, np.inf)
    rec = dict(scenario_id=case["id"], case_index=ci, repeat=rep, seed=seed, steps=steps,
               success_rate=float(r1[4]["success_rate"]), ttd_all=float(r1[4]["ttd_all"]),
               detected_at=[float(v) if np.isfinite(v) else None for v in det])
    return None, steps, rec


os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")