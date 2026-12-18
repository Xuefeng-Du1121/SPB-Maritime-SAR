"""M2 regression (05 sec 5, M2).

1. The paper-time planners (sector search, expanding square, ant colony, PVF-greedy) on SPBSearchEnv + LegacyPF,
   test split, 50 repeats per case, must give the same per-episode detection times as the anchor paper's stored
   runs (runs/complete-paper-v4/eval/test-<name>).
2. The later (2026-10-22) extra_planners.py must issue the same actions as the paper-time copy.
3. The relocating patterns must relocate after detections (smoke run, 2 cases x 3 repeats).
Writes results/m2/m2_regression.json."""
import importlib.util
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
PAPER = pathlib.Path("/home/ubuntu-a/data/peva-phys-residual/runs/complete-paper-v4/eval")
LATER = pathlib.Path("/home/ubuntu-a/data/peva-phys-residual/tools/extra_planners.py")
PLANNERS = ["sector-search", "expanding-square", "aco-search", "pvf-greedy"]
_cache = {}


def _split(name):
    from sbsar.validation import m1
    if name not in _cache:
        _cache[name] = m1.load(name)
    return _cache[name]


def _env(pool, case, expose=False):
    from sbsar.env_spb import SPBSearchEnv
    return SPBSearchEnv(pool.field, case["origin_lonlat"], case["start_utc"], pool.cfg,
                        truth_diffusion_range=(.5, 4.), drift_error_bound_mps=.1, expose_confirmations=expose)


def episode(job):
    import torch
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    name, ci, rep = job
    pool, cases = _split("test")
    env = _env(pool, cases[ci], expose=name.endswith("-reloc"))
    seed = 820000 + 1000 * ci + rep
    obs, _ = env.reset(seed)
    pl = make_planner(name, pool.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, pool.cfg, None))
    det = np.where(env.found, env.detected_at, np.inf)
    return dict(planner=name, scenario_id=cases[ci]["id"], repeat=rep, seed=seed, success_rate=float(info["success_rate"]),
                ttd_all=float(info["ttd_all"]), detected_at=[float(v) if np.isfinite(v) else None for v in det],
                relocations=getattr(pl, "relocations", None))


def version_check(job):
    """Drive with the paper-time planner; at every step the later planner must return the same action."""
    import torch
    from sbsar.policies.paper_planners import EXTRA as OLD
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("later_planners", LATER)
    later = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(later)
    name, ci, rep = job
    pool, cases = _split("test")
    env = _env(pool, cases[ci])
    obs, _ = env.reset(820000 + 1000 * ci + rep)
    a, b = OLD[name](), later.EXTRA[name]()
    a.reset(obs)
    b.reset(obs)
    steps = 0
    while not env.done:
        x, y = a.act(obs, pool.cfg), b.act(obs, pool.cfg)
        if not np.array_equal(x, y):
            return dict(planner=name, case=ci, repeat=rep, identical=False, step=steps)
        obs, *_ = env.step(x)
        steps += 1
    return dict(planner=name, case=ci, repeat=rep, identical=True, steps=steps)


if __name__ == "__main__":
    t0 = time.time()
    _, cases = _split("test")
    jobs = [(n, ci, r) for n in PLANNERS for ci in range(len(cases)) for r in range(50)]
    jobs += [(n, ci, r) for n in ("sector-search-reloc", "expanding-square-reloc") for ci in range(len(cases)) for r in range(3)]
    vjobs = [(n, ci, r) for n in ("sector-search", "expanding-square", "aco-search") for ci in range(len(cases)) for r in range(2)]
    with Pool(int(os.environ.get("M2_PROCS", "3"))) as p:
        res = p.map(episode, jobs, chunksize=1)
        ver = p.map(version_check, vjobs, chunksize=1)
    out = dict(planners={}, version_check=ver, later_planners_identical=all(v["identical"] for v in ver))
    for n in PLANNERS:
        paper = {(r["scenario_id"], r["repeat"]): r for r in map(json.loads, (PAPER / f"test-{n}" / "episodes.jsonl").read_text().splitlines())}
        ours = [r for r in res if r["planner"] == n]
        same = sum(paper[(r["scenario_id"], r["repeat"])]["detected_at"] == r["detected_at"] for r in ours)
        out["planners"][n] = dict(episodes=len(ours), identical_detected_at=int(same),
                                  success_rate=float(np.mean([r["success_rate"] for r in ours])),
                                  ttd_all=float(np.mean([r["ttd_all"] for r in ours])),
                                  paper_success_rate=float(np.mean([r["success_rate"] for r in paper.values()])),
                                  paper_ttd_all=float(np.mean([r["ttd_all"] for r in paper.values()])))
    for n in ("sector-search-reloc", "expanding-square-reloc"):
        ours = [r for r in res if r["planner"] == n]
        out["planners"][n] = dict(episodes=len(ours), success_rate=float(np.mean([r["success_rate"] for r in ours])),
                                  ttd_all=float(np.mean([r["ttd_all"] for r in ours])),
                                  relocations=[r["relocations"] for r in ours],
                                  note="smoke run only (B0 belief); not a result")
    out["bit_exact_vs_paper"] = all(out["planners"][n]["identical_detected_at"] == out["planners"][n]["episodes"] for n in PLANNERS)
    out["runtime_s"] = round(time.time() - t0, 1)
    (ROOT / "results/m2").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/m2/m2_regression.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "version_check"}, indent=2))