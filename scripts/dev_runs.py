"""Dev-set runs for the power calculation and B1 tuning (02 sec 6.5 execution rules, 2026-10-26).

  icc: GLAD, G=3, r0<=2 km, delay 12 h, clusters not used by the pilot; 40 days x 3 clusters (seed 20261027); B0, B4
  ts:  Tier S dev scenarios, delay 12 h, 100 episodes (seeds 960000 + r); B2, B4
  b1:  the 151 pilot episodes; B0 model with D in {10, 100, 300, 1000, 3000} m^2/s
Model and belief settings are those frozen in results/pilot/setup.json. Writes results/dev/runs.jsonl.
DEV_LIMIT=n keeps n episodes per set (smoke run, separate output file)."""
import calendar
import datetime as dt
import json
import os
import pathlib
import sys
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

import pilot_glad as P  # noqa: E402

SEED_ICC, ICC_DAYS, ICC_PER_DAY = 20261027, 40, 3
D_GRID = [10.0, 100.0, 300.0, 1000.0, 3000.0]
TS_N, TS_DELAY, TS_SEED = 100, 12 * 3600.0, 960000
OUT = ROOT / "results/dev"


def icc_records():
    used = {(e["t0"], tuple(e["ids"])) for e in json.loads((ROOT / "results/pilot/setup.json").read_text())["episodes"]}
    recs = [json.loads(l) for l in open(P.G0 / "results/gate0_v1/records.jsonl")]
    recs = [r for r in recs if r["G"] == 3 and r["D"] == 12 and r["r0"] <= 2.0 and (r["t0"], tuple(r["ids"])) not in used]
    by = {}
    for r in recs:
        by.setdefault(r["day"], []).append(r)
    days = sorted(d for d, v in by.items() if len(v) >= ICC_PER_DAY)
    rng = np.random.default_rng(SEED_ICC)
    pick = sorted(rng.choice(days, size=min(ICC_DAYS, len(days)), replace=False))
    return [r for d in pick for r in (by[d][i] for i in sorted(rng.choice(len(by[d]), ICC_PER_DAY, replace=False)))]


def build(records, glad, current, base):
    """Same construction as pilot_glad.episodes, with its own LKP-error seeds (base + j)."""
    from peva_sim.real_env import LocalFrame
    eps = []
    for j, r in enumerate(records):
        t0 = calendar.timegm(dt.datetime.fromisoformat(r["t0"]).timetuple())
        K = (r["D"] + P.TAIL_H) * 4 + 1
        t = t0 + 900.0 * np.arange(K)
        lonlat = np.array([[glad[i][int(x)] for x in t] for i in r["ids"]])
        cen = lonlat.mean(0)
        frame = LocalFrame(cen[0], 40000.0)
        mu0 = frame.inverse(frame.project(cen[0]) + np.random.default_rng([P.SEED, base + j]).normal(0, P.SIGMA0, 2))
        b = np.gradient(frame.project(cen), 900.0, axis=0) - current.query(t, cen[:, 1], cen[:, 0])
        delay_s = r["D"] * 3600.0
        eps.append(dict(index=base + j, day=r["day"], t0=r["t0"], ids=r["ids"], t0_utc=t0, delay_s=delay_s,
                        mu0_lonlat=mu0.tolist(), t_utc=t.tolist(), lonlat=lonlat.tolist(),
                        oracle=dict(t_rel=(t - t0 - delay_s).tolist(), b=b.tolist(), x0_lonlat=cen[0].tolist())))
    return eps


_ts = {}


def run(job):
    import torch
    from sbsar.belief.spb import IncidentModel, NestedPF
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    kind = job[0]
    if kind == "glad":
        _, set_name, ep, label, mode, model_kw, bkw = job
        from sbsar.tier_r import TierREnv
        f = P._fields()
        belief = NestedPF(mode, IncidentModel(**model_kw), **bkw)
        env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief)
        obs, info = env.reset(P.SEED_EVAL + ep["index"])
        key = dict(index=ep["index"], day=ep["day"])
    else:
        _, set_name, rep, label, mode, bkw, *rest = job
        import dataclasses
        from sbsar import tier_s
        if not _ts:
            pool, wind, rows = tier_s.load()
            _ts.update(pool=pool, wind=wind, rows=[r for r in rows if r["split"] in ("train", "validation")])
        row = _ts["rows"][rep % len(_ts["rows"])]
        delay_s = rest[0] * 3600.0 if rest else TS_DELAY
        cfg = _ts["pool"].cfg
        if delay_s >= 24 * 3600:  # 80 km region, 40 x 40 grid (2 km cells), 01 sec 6.2 step 4
            cfg = dataclasses.replace(cfg, region_m=80000.0, grid_side=40)
        belief = NestedPF(mode, IncidentModel(), **bkw)
        env = tier_s.TierSEnv(_ts["pool"].field, _ts["wind"], row["origin_lonlat"], row["start_utc"], delay_s, cfg,
                              belief=belief)
        obs, info = env.reset(TS_SEED + rep)
        key = dict(index=rep, day=row["id"])
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    return dict(set=set_name, belief=label, **key, success_rate=info["success_rate"], ttd_all=info["ttd_all"],
                all_found=bool(env.found.all()), outside_at_start=info["outside_at_start"])


if __name__ == "__main__":
    limit = int(os.environ.get("DEV_LIMIT", "0"))
    setup = json.loads((ROOT / "results/pilot/setup.json").read_text())
    model_kw, kw = setup["model"], setup["belief_kw"]
    glad = P.read_glad()
    cur = P._fields()["cur"]
    pilot_eps = P.episodes(glad, cur)
    assert [e["index"] for e in pilot_eps] == [e["index"] for e in setup["episodes"]]
    icc_eps = build(icc_records(), glad, cur, base=10000)
    if limit:
        pilot_eps, icc_eps = pilot_eps[:limit], icc_eps[:limit]
    sets = os.environ.get("DEV_SETS", "icc,ts,b1").split(",")
    grid = [float(x) for x in os.environ["DEV_DGRID"].split(",")] if "DEV_DGRID" in os.environ else D_GRID
    jobs = []
    for e in icc_eps if "icc" in sets else []:
        jobs += [("glad", "icc", e, "B0", "fixed", model_kw, {}), ("glad", "icc", e, "B4", "shared", model_kw, kw)]
    for r in range(limit or TS_N) if "ts" in sets else []:
        jobs += [("ts", "ts", r, "B2", "independent", kw), ("ts", "ts", r, "B4", "shared", kw)]
    for delay_h in (2, 24) if "h3" in sets else []:  # H3 input: Tier S, B0 vs B4 at delay 2 h (40 km) and 24 h (80 km)
        for r in range(limit or TS_N):
            jobs += [("ts", f"h3-d{delay_h}", r, "B0", "fixed", {}, delay_h),
                     ("ts", f"h3-d{delay_h}", r, "B4", "shared", kw, delay_h)]
    for D in grid if "b1" in sets else []:
        for e in pilot_eps:
            jobs.append(("glad", "b1", e, f"B1-D{D:g}", "fixed", model_kw, dict(diffusion_m2s=D)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "icc_episodes.json").write_text(json.dumps([{k: e[k] for k in ("index", "day", "t0", "ids", "mu0_lonlat")} for e in icc_eps], indent=1))
    name = "runs_limit.jsonl" if limit else os.environ.get("DEV_OUT", "runs.jsonl")
    print("jobs", len(jobs), flush=True)
    with Pool(int(os.environ.get("DEV_PROCS", "4"))) as p, open(OUT / name, "w") as fh:
        for i, r in enumerate(p.imap_unordered(run, jobs, chunksize=1)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if limit:
                print(r, flush=True)
    print("done", flush=True)
