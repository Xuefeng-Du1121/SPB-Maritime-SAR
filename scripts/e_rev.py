"""E-REV: revision analyses M5 (GLORYS12 product error) and M6 (PVF-greedy peak switching), as frozen in
configs/erev_frozen_plan.json. EREV_DRY=1: 2 episodes (results/erev_dryrun). Writes results/erev/{runs.jsonl, summary.json}."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import time
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
import numpy as np  # noqa: E402

import e1_laser as E  # noqa: E402

PLAN = json.loads((ROOT / "configs/erev_frozen_plan.json").read_text())
DRY = os.environ.get("EREV_DRY") == "1"
SEED = PLAN["seeds"]["bootstrap"]
_G = {}


def glorys_shifted():
    """GLORYS12 as the forecast product: a copy of the field whose time axis carries the -43200 s shift."""
    if "g" not in _G:
        f = E.fields("laser")
        g = copy.copy(f["glorys"])
        g.time = np.asarray(f["glorys"].time, float) - f["shift"]
        _G["g"] = g
    return _G["g"]


class InstrumentedGreedy:
    """PVF-greedy of E1 with the same actions; records the selected cell, heading and field flatness."""

    def __init__(self, base):
        self.base, self.sel, self.head, self.top2 = base, [], [], []

    def reset(self, obs):
        return self.base.reset(obs)

    def act(self, obs, cfg, state=None):
        b = self.base
        points = np.asarray(obs["prior_grid_m"], float)
        positions = np.asarray(obs["positions_m"], float)
        available = np.asarray(obs["value_density"], float).copy()
        srt = np.sort(available)[::-1]
        self.top2.append(float(srt[1] / srt[0]) if srt[0] > 0 else np.nan)
        sel = []
        for p in positions:
            score = available / (1 + np.linalg.norm(points - p, axis=1) / b.travel_m)
            k = int(np.argmax(score)); sel.append(k)
            available *= 1 - np.exp(-np.sum((points - points[k]) ** 2, axis=1) / (2 * b.exclusion_m ** 2))
        a = b.act(obs, cfg, state)
        self.sel.append(sel)
        self.head.append(np.arctan2(a[:, 1], a[:, 0]))
        return a

    def metrics(self, points, dt_s):
        S, H = np.asarray(self.sel), np.asarray(self.head)
        if len(S) < 2:
            return dict(switch_rate=np.nan, turn_deg=np.nan, top2_ratio=np.nan)
        jump = np.linalg.norm(points[S[1:]] - points[S[:-1]], axis=-1) > 2000.0
        hours = (len(S) - 1) * dt_s / 3600.0
        dh = np.abs(np.angle(np.exp(1j * (H[1:] - H[:-1]))))
        return dict(switch_rate=float(jump.sum() / (S.shape[1] * hours)), turn_deg=float(np.degrees(dh).mean()),
                    top2_ratio=float(np.nanmean(self.top2)))


def run(job):
    import torch
    from sbsar.tier_r import TierREnv
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    part, ep, label, model_kw, seed = job
    f = E.fields("laser")
    belief = E.make_belief(label, model_kw)
    cur = glorys_shifted() if part == "m5" else f["cur"]
    env = TierREnv(cur, f["wind"], ep, f["cfg"], belief=belief, alt_currents=[(f["glorys"], f["shift"])])
    t0 = time.time()
    obs, info = env.reset(seed)
    planner = "anchor" if part == "m5" else "pvf-greedy"
    pl = make_planner(planner, env.cfg)
    if part == "m6":
        pl = InstrumentedGreedy(pl)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    row = dict(part=part, planner=planner, index=ep["index"], day=ep["day"], comp=ep.get("comp", "drogued"), belief=label,
               success_rate=info["success_rate"], ttd_all=info["ttd_all"], all_found=bool(env.found.all()),
               outside_at_start=info["outside_at_start"],
               detected_at=[float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)],
               wall_s=round(time.time() - t0, 1))
    if part == "m6":
        row.update(pl.metrics(np.asarray(obs["prior_grid_m"], float), env.cfg.dt_s))
    return row


def forecast_rms(eps, sampler_field):
    from peva_sim.real_env import LocalFrame
    from sbsar.forcing import FieldSampler
    s, out = FieldSampler(sampler_field), []
    for e in eps:
        t, ll = np.asarray(e["t_utc"], float), np.asarray(e["lonlat"], float).mean(0)
        k = int(round(e["delay_s"] / 900.0)) + 1
        t, ll = t[:k], ll[:k]
        v = np.gradient(LocalFrame(ll[0], 40000.0).project(ll), 900.0, axis=0)
        out.append(v - s.query(t, ll[:, 1], ll[:, 0]))
    return float(np.sqrt(np.mean(np.concatenate(out) ** 2) * 2))


def paired(rows, a, b, key="success_rate", B=2000):
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["day"]), {})[r["belief"]] = r[key]
    d = [(day, v[a] - v[b]) for (i, day), v in by.items() if a in v and b in v and np.isfinite(v[a] - v[b])]
    days = sorted({x for x, _ in d})
    s = np.array([sum(v for x, v in d if x == day) for day in days])
    n = np.array([sum(1 for x, _ in d if x == day) for day in days])
    w = np.random.default_rng(SEED).multinomial(len(days), np.full(len(days), 1 / len(days)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p_one_sided=float((np.sum(boot <= 0) + 1) / (B + 1)), n_episodes=int(n.sum()), n_days=len(days))


def analyse(rows, meta):
    m5 = [r for r in rows if r["part"] == "m5"]; m6 = [r for r in rows if r["part"] == "m6"]
    out = dict(meta=meta)
    if m5:
        outside = float(np.mean([r["outside_at_start"] for r in m5]))
        out["m5"] = dict(outside_at_start=outside, flagged=bool(outside > 0.10),
                         means={b: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                                        ttd_all=float(np.mean([x["ttd_all"] for x in v])))
                                for b in PLAN["m5"]["beliefs"] for v in [[x for x in m5 if x["belief"] == b]] if v},
                         contrasts={f"{a}-{b}": paired(m5, a, b) for a, b in
                                    (("B4", "B1"), ("B4", "B0"), ("B4", "B2"), ("B4", "B3"), ("B3", "B1"), ("B1", "B0"))})
    if m6:
        e1 = {(r["index"], r["belief"]): r for r in map(json.loads, open(ROOT / "results/e1/runs.jsonl"))
              if r["planner"] == "pvf-greedy"}
        bad = [(r["index"], r["belief"]) for r in m6 if (r["index"], r["belief"]) in e1
               and e1[(r["index"], r["belief"])]["detected_at"] != r["detected_at"]]
        out["m6"] = dict(sanity=dict(compared=sum((r["index"], r["belief"]) in e1 for r in m6), mismatches=len(bad),
                                     first=bad[:5]),
                         means={b: {k: float(np.nanmean([x[k] for x in m6 if x["belief"] == b]))
                                    for k in ("success_rate", "switch_rate", "turn_deg", "top2_ratio")}
                                for b in PLAN["m6"]["beliefs"]},
                         contrasts={k: paired(m6, "B4", "B3", key=k) for k in ("switch_rate", "turn_deg", "top2_ratio",
                                                                             "success_rate")})
    return out


if __name__ == "__main__":
    out_dir = ROOT / ("results/erev_dryrun" if DRY else "results/erev")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not DRY:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    t_start = time.time()
    n = 2 if DRY else 200
    E.fields("laser")
    cl = E.select_clusters()[:n]
    lkw = json.loads((ROOT / "results/e1/setup.json").read_text())["model"]
    leps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), E.fields("laser")["cur"], lkw["sigma0_m"])
    jobs = [("m5", e, b, lkw, E.EVAL_SEED + e["index"]) for e in leps for b in PLAN["m5"]["beliefs"]]
    jobs += [("m6", e, b, lkw, E.EVAL_SEED + e["index"]) for e in leps for b in PLAN["m6"]["beliefs"]]
    meta = dict(n_episodes=len(leps), n_jobs=len(jobs), forecast_rms_mps=dict(
        multiobs=forecast_rms(leps, E.fields("laser")["cur"]), glorys=forecast_rms(leps, glorys_shifted())))
    print(json.dumps(meta), flush=True)
    rows = []
    with Pool(int(os.environ.get("EREV_PROCS", "8"))) as p, open(out_dir / "runs.jsonl", "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r) + "\n"); fh.flush()
    meta["runtime_s"] = round(time.time() - t_start, 1)
    (out_dir / "summary.json").write_text(json.dumps(analyse(rows, meta), indent=1))
    print("done", meta["runtime_s"], flush=True)
