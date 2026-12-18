"""E3-R: persistence forecast on Tier R (Gulf of Mexico), as frozen in configs/e3r_frozen_plan.json.
E3R_DRY=1: 2 episodes per dataset (results/e3r_dryrun). Writes results/e3r/{runs.jsonl, summary.json}."""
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
import pilot_glad as P  # noqa: E402

PLAN = json.loads((ROOT / "configs/e3r_frozen_plan.json").read_text())
DRY = os.environ.get("E3R_DRY") == "1"
SEED = 20261108


def run(job):
    import torch
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    key, cell, ep, label, model_kw, seed = job
    f = E.fields(key)
    belief = E.make_belief(label, model_kw)
    lag = None if cell["lag_d"] is None else cell["lag_d"] * 86400.0
    env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief, alt_currents=[(f["glorys"], f["shift"])],
                   forecast_lag_s=lag)
    t0 = time.time()
    obs, info = env.reset(seed)
    from sbsar.policies import make_planner
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    return dict(dataset=key, cell=cell["id"], index=ep["index"], day=ep["day"], comp=ep.get("comp", "drogued"),
                delay_h=ep["delay_s"] / 3600, belief=label, success_rate=info["success_rate"], ttd_all=info["ttd_all"],
                all_found=bool(env.found.all()), outside_at_start=info["outside_at_start"],
                detected_at=[float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)],
                wall_s=round(time.time() - t0, 1))


def forecast_rms(key, eps, lag_d):
    """rms over episodes and [t0, t0 + delay] of recorded centroid velocity minus the forecast current at the centroid."""
    from peva_sim.real_env import LocalFrame
    cur, out = E.fields(key)["cur"], []
    for e in eps:
        t, ll = np.asarray(e["t_utc"], float), np.asarray(e["lonlat"], float).mean(0)
        k = int(round(e["delay_s"] / 900.0)) + 1
        t, ll = t[:k], ll[:k]
        fr = LocalFrame(ll[0], 40000.0)
        v = np.gradient(fr.project(ll), 900.0, axis=0)
        tf = t if lag_d is None else np.full_like(t, e["t0_utc"] - lag_d * 86400.0)
        out.append(v - cur.query(tf, ll[:, 1], ll[:, 0]))
    return float(np.sqrt(np.mean(np.concatenate(out) ** 2) * 2))


def paired(rows, a, b, key="success_rate", B=2000):
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["day"]), {})[r["belief"]] = r[key]
    d = [(day, v[a] - v[b]) for (i, day), v in by.items() if a in v and b in v]
    if not d:
        return None
    days = sorted({x for x, _ in d})
    s = np.array([sum(v for x, v in d if x == day) for day in days])
    n = np.array([sum(1 for x, _ in d if x == day) for day in days])
    w = np.random.default_rng(SEED).multinomial(len(days), np.full(len(days), 1 / len(days)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p_one_sided=float((np.sum(boot <= 0) + 1) / (B + 1)), n_episodes=int(n.sum()), n_days=len(days))


def analyse(rows):
    out = {}
    for key in sorted({r["dataset"] for r in rows}):
        for c in [x["id"] for x in PLAN["cells"]]:
            sub = [r for r in rows if r["dataset"] == key and r["cell"] == c]
            if not sub:
                continue
            outside = float(np.mean([r["outside_at_start"] for r in sub]))
            out[f"{key}|{c}"] = dict(
                outside_at_start=outside, flagged=bool(outside > 0.10),
                means={b: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                               ttd_all=float(np.mean([x["ttd_all"] for x in v])), all_found=float(np.mean([x["all_found"] for x in v])))
                       for b in PLAN["beliefs"] for v in [[x for x in sub if x["belief"] == b]] if v},
                contrasts={f"{a}-{b}": paired(sub, a, b) for a, b in (("B4", "B1"), ("B4", "B0"), ("B3", "B1"), ("B1", "B0"), ("B4", "B3"))},
                ttd={f"{a}-{b}": paired(sub, a, b, "ttd_all") for a, b in (("B4", "B1"), ("B4", "B0"))})
    return out


def e1_sanity(rows):
    e1 = {(r["index"], r["belief"]): r for r in map(json.loads, open(ROOT / "results/e1/runs.jsonl")) if r["planner"] == "anchor"}
    mine = [r for r in rows if r["dataset"] == "laser" and r["cell"] == "an"]
    bad = [(r["index"], r["belief"]) for r in mine if (r["index"], r["belief"]) in e1 and
           (e1[(r["index"], r["belief"])]["detected_at"] != r["detected_at"])]
    n = sum((r["index"], r["belief"]) in e1 for r in mine)
    return dict(compared=n, mismatches=len(bad), first=bad[:10])


if __name__ == "__main__":
    out_dir = ROOT / ("results/e3r_dryrun" if DRY else "results/e3r")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not DRY:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    t_start = time.time()
    n = 2 if DRY else None
    # LASER: the E1 selection and build (same mu0), first 200 = E1 desc set
    E.fields("laser")
    cl = E.select_clusters()[: n or 200]
    lkw = json.loads((ROOT / "results/e1/setup.json").read_text())["model"]
    leps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), E.fields("laser")["cur"], lkw["sigma0_m"])
    # GLAD: the pilot episodes whose t0 - 2 d lies inside the 2012 forcing
    E.fields("glad")
    gkw = dict(json.loads((ROOT / "results/pilot/setup.json").read_text())["model"], class_lam_offset=[0.0])
    t_first = float(E.fields("glad")["cur"].time[0])
    geps_all = P.episodes(P.read_glad(), E.fields("glad")["cur"])
    geps = [dict(e, target_class=[0, 0, 0], comp="drogued") for e in geps_all if e["t0_utc"] - 2 * 86400 >= t_first][:n]
    jobs = []
    for c in PLAN["cells"]:
        jobs += [("laser", c, e, b, lkw, E.EVAL_SEED + e["index"]) for e in leps for b in PLAN["beliefs"]]
        jobs += [("glad", c, e, b, gkw, P.SEED_EVAL + e["index"]) for e in geps for b in PLAN["beliefs"]]
    diag = {f"{k}|{c['id']}": forecast_rms(k, eps, c["lag_d"]) for k, eps in (("laser", leps), ("glad", geps)) for c in PLAN["cells"]}
    meta = dict(n_laser=len(leps), n_glad=len(geps), n_glad_dropped=len(geps_all) - len(geps), n_jobs=len(jobs),
                forecast_rms_mps=diag)
    (out_dir / "setup.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    rows = []
    with Pool(int(os.environ.get("E3R_PROCS", "8"))) as p, open(out_dir / "runs.jsonl", "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    summ = dict(cells=analyse(rows), e1_sanity=e1_sanity(rows), primary_cell="laser|L1", **meta,
                runtime_s=round(time.time() - t_start, 1))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ("e1_sanity", "forecast_rms_mps", "runtime_s")}, indent=1))
    for k, v in summ["cells"].items():
        print(k, "out", round(v["outside_at_start"], 3), {b: round(m["success_rate"], 3) for b, m in v["means"].items()},
              "B4-B1", v["contrasts"]["B4-B1"] and round(v["contrasts"]["B4-B1"]["mean"], 3))
