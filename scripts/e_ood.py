"""E-OOD: Tier R-OOD cross-basin GDP chance pairs, as frozen in configs/eood_frozen_plan.json.
EOOD_DRY=1: 2 episodes per basin, 1 replicate (results/eood_dryrun). Writes results/eood/{setup.json, runs.jsonl, summary.json}."""
import hashlib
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

PLAN = json.loads((ROOT / "configs/eood_frozen_plan.json").read_text())
G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0")
GDP = G0 / "raw/gdp"
WIN = G0 / "results/ood_m0/windows.json"
DRY = os.environ.get("EOOD_DRY") == "1"
SEED, EVAL_SEED, DELAY_H, TAIL_H, REPS, SIGMA0 = 20261108, 990000, 12, 3, 5, 2000.0
INV = ROOT / "configs/formal-ocean-forcing-inventory-v1.json"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---- data -----------------------------------------------------------------------------------------------------------
def read_gdp(ids):
    """{id: {t_utc: (lon, lat)}} for the requested drifters, from the frozen hourly copy (manifest hashes checked)."""
    man = json.loads((GDP / "manifest.json").read_text())
    for v in ("id", "rowsize", "time", "lat", "lon"):
        if sha(GDP / f"{v}.npy") != man["files"][v]["sha256"]:
            raise ValueError(f"GDP {v}.npy hash mismatch")
    gid = np.load(GDP / "id.npy")
    rs = np.load(GDP / "rowsize.npy").astype(np.int64)
    start = np.concatenate([[0], np.cumsum(rs)[:-1]])
    t_all, la_all, lo_all = (np.load(GDP / f"{v}.npy", mmap_mode="r") for v in ("time", "lat", "lon"))
    out = {}
    for i in ids:
        j = int(np.flatnonzero(gid == i)[0])
        a, b = start[j], start[j] + rs[j]
        t = np.asarray(t_all[a:b])
        if np.issubdtype(t.dtype, np.datetime64):
            t = t.astype("datetime64[s]").astype(np.int64)
        out[int(i)] = {int(x): (float(lo), float(la)) for x, lo, la in zip(t.astype(np.int64), lo_all[a:b], la_all[a:b])}
    return out


def window_for(basin, t0):
    for w in basin["windows"]:
        if w["start_utc"] <= t0 - 0 and t0 + (DELAY_H + TAIL_H) * 3600 <= w["end_utc"]:
            return w
    raise ValueError(f"no forcing window covers t0 {t0}")


def build(win, tracks):
    from peva_sim.real_env import LocalFrame
    eps, k = [], 0
    for bname in ("kuroshio", "gulfstream"):
        basin = win["basins"][bname]
        for e in basin["episodes"]:
            t0 = int(e["t0_utc"])
            t = t0 + 3600.0 * np.arange(DELAY_H + TAIL_H + 1)
            lonlat = np.array([[tracks[i][int(x)] for x in t] for i in e["ids"]])  # KeyError = missing fix: stop
            cen = lonlat.mean(0)
            frame = LocalFrame(cen[0], 40000.0)
            mu0 = frame.inverse(frame.project(cen[0]) + np.random.default_rng([SEED, k]).normal(0, SIGMA0, 2))
            sep = frame.project(lonlat[:, 0]) - frame.project(cen[0])
            w = window_for(basin, t0)
            eps.append(dict(index=k, basin=bname, day=f"{bname}:{t0 // 86400}", t0_utc=t0, ids=e["ids"], r0_km=e["r0_km"],
                            delay_s=DELAY_H * 3600.0, target_class=[0, 0], mu0_lonlat=mu0.tolist(), t_utc=t.tolist(),
                            lonlat=lonlat.tolist(), sep_var_m2=float(sep.var(axis=0, ddof=1).mean()), window=w,
                            oracle=dict(t_rel=(t - t0 - DELAY_H * 3600.0).tolist(), x0_lonlat=cen[0].tolist())))
            k += 1
    return eps


_F = {}


def fields(w):
    key = w["current"]
    if key not in _F:
        from sbsar.tier_r import SurfaceField
        cm = json.loads((G0 / w["current"].replace(".nc", ".manifest.json")).read_text())
        wm = json.loads((G0 / w["wind"].replace(".nc", ".manifest.json")).read_text())
        _F[key] = (SurfaceField(G0 / w["current"], "uo", "vo", cm["sha256"]),
                   SurfaceField(G0 / w["wind"], "eastward_wind", "northward_wind", wm["sha256"]))
    return _F[key]


def add_oracle_b(eps):
    """b(t) = recorded centroid velocity minus the forecast current at the centroid (as E1 build)."""
    from peva_sim.real_env import LocalFrame
    for e in eps:
        cur = fields(e["window"])[0]
        t, ll = np.asarray(e["t_utc"], float), np.asarray(e["lonlat"], float).mean(0)
        fr = LocalFrame(ll[0], 40000.0)
        e["oracle"]["b"] = (np.gradient(fr.project(ll), 3600.0, axis=0) - cur.query(t, ll[:, 1], ll[:, 0])).tolist()


def forecast_rms(eps):
    out = {}
    for b in ("kuroshio", "gulfstream"):
        v = [np.asarray(e["oracle"]["b"], float)[: DELAY_H + 1] for e in eps if e["basin"] == b]
        out[b] = float(np.sqrt(np.mean(np.concatenate(v) ** 2) * 2)) if v else None
    return out


# ---- runs -----------------------------------------------------------------------------------------------------------
def run(job):
    import dataclasses

    import torch
    from peva_sim.env import Config
    from sbsar.policies import make_planner
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    ep, label, model_kw, rep = job
    cur, wind = fields(ep["window"])
    cfg = dataclasses.replace(Config(**json.loads(INV.read_text())["config"]), n_targets=2)
    belief = E.make_belief(label, model_kw)
    env = TierREnv(cur, wind, ep, cfg, belief=belief)
    t0 = time.time()
    obs, info = env.reset(EVAL_SEED + 10 * ep["index"] + rep)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    return dict(index=ep["index"], rep=rep, basin=ep["basin"], day=ep["day"], belief=label,
                success_rate=info["success_rate"], ttd_all=info["ttd_all"], all_found=bool(env.found.all()),
                outside_at_start=info["outside_at_start"], land=env.current.n_land, clamped=env.current.n_clamped,
                detected_at=[float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)],
                wall_s=round(time.time() - t0, 1))


# ---- analysis -------------------------------------------------------------------------------------------------------
def paired(rows, a, b, key="success_rate", B=2000):
    """Mean of (a - b) over episode-replicates; CI by bootstrap over (basin, launch day) clusters."""
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["rep"], r["day"]), {})[r["belief"]] = r[key]
    d = [(day, v[a] - v[b]) for (i, rep, day), v in by.items() if a in v and b in v]
    if not d:
        return None
    days = sorted({x for x, _ in d})
    s = np.array([sum(v for x, v in d if x == day) for day in days])
    n = np.array([sum(1 for x, _ in d if x == day) for day in days])
    w = np.random.default_rng(SEED).multinomial(len(days), np.full(len(days), 1 / len(days)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p_one_sided=float((np.sum(boot <= 0) + 1) / (B + 1)), n=int(n.sum()), n_clusters=len(days))


CONTRASTS = (("B4", "B1"), ("B4", "B0"), ("B4", "B2"), ("B3", "B1"), ("B4", "B3"), ("B5", "B4"))


def describe(sub):
    return dict(outside_at_start=float(np.mean([r["outside_at_start"] for r in sub])),
                n_episodes=len({r["index"] for r in sub}), n_days=len({r["day"] for r in sub}),
                land=int(sum(r["land"] for r in sub)), clamped=int(sum(r["clamped"] for r in sub)),
                means={b: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                               ttd_all=float(np.mean([x["ttd_all"] for x in v])), all_found=float(np.mean([x["all_found"] for x in v])))
                       for b in PLAN["beliefs"] for v in [[x for x in sub if x["belief"] == b]] if v},
                contrasts={f"{a}-{b}": paired(sub, a, b) for a, b in CONTRASTS},
                ttd_B4_B1=paired(sub, "B4", "B1", "ttd_all"))


def analyse(rows):
    basins = {b: describe([r for r in rows if r["basin"] == b]) for b in sorted({r["basin"] for r in rows})}
    flagged = {b: bool(v["outside_at_start"] > 0.10) for b, v in basins.items()}
    keep = [b for b, f in flagged.items() if not f]
    pooled = describe([r for r in rows if r["basin"] in keep]) if keep else None
    return dict(basins=basins, flagged=flagged, pooled_basins=keep, pooled=pooled,
                primary=None if pooled is None else pooled["contrasts"]["B4-B1"])


if __name__ == "__main__":
    out_dir = ROOT / ("results/eood_dryrun" if DRY else "results/eood")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not DRY:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    t_start = time.time()
    win = json.loads(WIN.read_text())
    ids = sorted({i for b in win["basins"].values() for e in b["episodes"] for i in e["ids"]})
    eps = build(win, read_gdp(ids))
    add_oracle_b(eps)
    if DRY:
        eps = [e for b in ("kuroshio", "gulfstream") for e in [x for x in eps if x["basin"] == b][:2]]
    setup = json.loads((ROOT / "results/pilot/setup.json").read_text())["model"]
    sig_eps = float(np.sqrt(np.mean([e["sep_var_m2"] for e in eps])))
    model_kw = dict(setup, sigma_eps_m=sig_eps, class_lam_offset=[0.0])
    reps = 1 if DRY else REPS
    jobs = [(e, b, model_kw, r) for e in eps for r in range(reps) for b in PLAN["beliefs"]]
    meta = dict(plan_sha256=sha(ROOT / "configs/eood_frozen_plan.json"), windows_sha256=sha(WIN), model=model_kw,
                n_episodes=len(eps), per_basin={b: sum(e["basin"] == b for e in eps) for b in ("kuroshio", "gulfstream")},
                n_jobs=len(jobs), forecast_rms_mps=forecast_rms(eps),
                episodes=[{k: e[k] for k in ("index", "basin", "day", "t0_utc", "ids", "r0_km", "mu0_lonlat")} for e in eps])
    (out_dir / "setup.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("n_episodes", "per_basin", "n_jobs", "forecast_rms_mps")}), flush=True)
    rows = []
    with Pool(int(os.environ.get("EOOD_PROCS", "8"))) as p, open(out_dir / "runs.jsonl", "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    summ = dict(analyse(rows), runtime_s=round(time.time() - t_start, 1))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(dict(primary=summ["primary"], flagged=summ["flagged"], runtime_s=summ["runtime_s"]), indent=1))
    for b, v in summ["basins"].items():
        print(b, "out", round(v["outside_at_start"], 3), {k: round(m["success_rate"], 3) for k, m in v["means"].items()},
              "B4-B1", v["contrasts"]["B4-B1"] and round(v["contrasts"]["B4-B1"]["mean"], 3))
