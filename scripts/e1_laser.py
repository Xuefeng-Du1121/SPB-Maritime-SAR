"""E1 on LASER, as frozen in configs/e1_frozen_plan.json (02 sec 6.1-6.5).

  --dry-run  the full belief x planner matrix on 2 GLAD pilot episodes (2012 forcing): catches errors; LASER untouched
  --unlock   one time only: check that src/, scripts/, configs/ are committed, write results/e1/UNLOCK.json, read the
             LASER positions of the selected clusters, run all cells, write results/e1/{runs.jsonl, summary.json}
"""
import argparse
import calendar
import datetime as dt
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
import numpy as np  # noqa: E402

import pilot_glad as P  # noqa: E402

PLAN_PATH = ROOT / "configs/e1_frozen_plan.json"
PLAN = json.loads(PLAN_PATH.read_text())
LASER = pathlib.Path("/home/ubuntu-a/data/spb-gate0/raw/laser/laser_spot_drifters_clean_v15.dat")
LASER_SHA = "ceebfb344534a62ecad858aaf12031b341be0eb61eb82ea591fb151a967814ba"
SEED, EVAL_SEED, DELAY_H, TAIL_H = 20261028, 970000, 12, 3
INV = ROOT / "configs/formal-ocean-forcing-inventory-v1.json"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ---- data -----------------------------------------------------------------------------------------------------------
def select_clusters():
    d = PLAN["dataset"]
    counts = json.loads((ROOT / "results/laser_m0/counts.json").read_text())
    path = ROOT / d["clusters_file"]
    if sha(path) != counts["clusters_sha256"]:
        raise ValueError("cluster file does not match the frozen count")
    f = d["filter"]
    cl = [c for c in map(json.loads, open(path)) if c["G"] == f["G"] and c["D"] == f["D"] and c["r0"] <= f["r0_max_km"]]
    idx = np.random.default_rng(d["sample_seed"]).choice(len(cl), d["n_confirm"], replace=False)
    return [cl[i] for i in idx]


def read_laser(ids):
    if sha(LASER) != LASER_SHA:
        raise ValueError("LASER hash mismatch")
    want, rows = set(ids), {}
    with open(LASER) as fh:
        for line in fh:
            if line.startswith("%"):
                continue
            p = line.split()
            if not p or p[0] not in want:
                continue
            t = calendar.timegm(dt.datetime.strptime(p[1] + " " + p[2][:8], "%Y-%m-%d %H:%M:%S").timetuple())
            rows.setdefault(p[0], {})[900 * int(np.floor(t / 900 + 0.5))] = (float(p[4]), float(p[3]))
    return rows


def build(cl, tracks, current, sigma0):
    from peva_sim.real_env import LocalFrame
    eps = []
    for k, c in enumerate(cl):
        t0 = int(c["t0_utc"])
        t = t0 + 900.0 * np.arange((DELAY_H + TAIL_H) * 4 + 1)
        lonlat = np.array([[tracks[i][int(x)] for x in t] for i in c["ids"]])
        cen = lonlat.mean(0)
        frame = LocalFrame(cen[0], 40000.0)
        mu0 = frame.inverse(frame.project(cen[0]) + np.random.default_rng([SEED, k]).normal(0, sigma0, 2))
        b = np.gradient(frame.project(cen), 900.0, axis=0) - current.query(t, cen[:, 1], cen[:, 0])
        sep = frame.project(lonlat[:, 0]) - frame.project(cen[0])
        delay_s = DELAY_H * 3600.0
        eps.append(dict(index=k, day=c["day"], t0_utc=t0, ids=c["ids"], comp=c["comp"], r0_km=c["r0"], delay_s=delay_s,
                        target_class=[0 if i[0] in "LM" else 1 for i in c["ids"]], mu0_lonlat=mu0.tolist(),
                        t_utc=t.tolist(), lonlat=lonlat.tolist(), sep_var_m2=float(sep.var(axis=0, ddof=1).mean()),
                        oracle=dict(t_rel=(t - t0 - delay_s).tolist(), b=b.tolist(), x0_lonlat=cen[0].tolist())))
    return eps


_F = {}


def fields(key):
    if key not in _F:
        from peva_sim.env import Config
        from sbsar.tier_r import SurfaceField
        if key == "laser":
            c, w, g = PLAN["forcing"]["current"], PLAN["forcing"]["wind"], PLAN["forcing"]["glorys"]
            cur, wind = SurfaceField(c[0], c[2], c[3], c[1]), SurfaceField(w[0], w[2], w[3], w[1])
            gpath, gshift = g[0], g[4]
        else:
            cur = SurfaceField(P.CUR[0], "uo", "vo", P.CUR[1])
            wind = SurfaceField(P.WIND[0], "eastward_wind", "northward_wind", P.WIND[1])
            gpath, gshift = "/home/ubuntu-a/data/spb-gate0/raw/forcing/glorys12_gom_2012.nc", -43200.0
        gman = json.loads(pathlib.Path(gpath).with_suffix(".manifest.json").read_text())
        _F[key] = dict(cur=cur, wind=wind, glorys=SurfaceField(gpath, "uo", "vo", gman["sha256"]), shift=gshift,
                       cfg=Config(**json.loads(INV.read_text())["config"]))
    return _F[key]


# ---- runs -----------------------------------------------------------------------------------------------------------
def make_belief(label, model_kw):
    from sbsar.belief.backward import BackwardReseedPF
    from sbsar.belief.ensemble import EnsembleMixPF
    from sbsar.belief.spb import IncidentModel, NestedPF
    spec = dict(PLAN["beliefs"][label])
    cls, mk = spec.pop("cls"), dict(model_kw)
    if "sigma_nu" in spec:
        mk["sigma_nu"] = spec.pop("sigma_nu")
    mk["class_lam_offset"] = tuple(mk["class_lam_offset"])
    model = IncidentModel(**mk)
    if cls == "NestedPF":
        return NestedPF(spec.pop("mode"), model, name=label, **spec)
    if cls == "BackwardReseedPF":
        return BackwardReseedPF(model, **spec)
    return EnsembleMixPF(model, **spec)


def run(job):
    import torch
    from sbsar.policies import make_planner
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    ep, label, planner, set_name, model_kw, key = job
    f = fields(key)
    belief = make_belief(label, model_kw)
    env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief, expose_confirmations=planner.endswith("-reloc"),
                   alt_currents=[(f["glorys"], f["shift"])])
    t0 = time.time()
    obs, info = env.reset(EVAL_SEED + ep["index"])
    pl = make_planner(planner, env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg, env.state() if planner == "oracle-target" else None))
    return dict(index=ep["index"], day=ep["day"], comp=ep.get("comp", "drogued"), set=set_name, planner=planner,
                belief=label, success_rate=info["success_rate"], ttd_all=info["ttd_all"], all_found=bool(env.found.all()),
                survival_score=info["survival_score"], outside_at_start=info["outside_at_start"],
                detected_at=[float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)],
                wall_s=round(time.time() - t0, 1), diag=belief.diagnostics())


def jobs_for(eps, model_kw, key, n_conf, n_desc):
    out = []
    for r in PLAN["runs"]:
        n = n_conf if r["n"] == "n_confirm" else n_desc
        bs = list(PLAN["beliefs"]) if r["beliefs"] == "all" else r["beliefs"]
        out += [(e, b, r["planner"], r["set"], model_kw, key) for e in eps[:n] for b in bs]
    return out


# ---- analysis -------------------------------------------------------------------------------------------------------
def paired(rows, a, b, key, B=2000):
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
    anc = [r for r in rows if r["planner"] == "anchor"]
    out = dict(H1=paired(anc, "B4", "B1", "success_rate"),
               secondary=dict(B4_B0_succ=paired(anc, "B4", "B0", "success_rate"), B4_B1_ttd=paired(anc, "B4", "B1", "ttd_all"),
                              B4_B0_ttd=paired(anc, "B4", "B0", "ttd_all")),
               by_comp={c: dict(B4_B1=paired([r for r in anc if r["comp"] == c], "B4", "B1", "success_rate"),
                                B3_B0=paired([r for r in anc if r["comp"] == c], "B3", "B0", "success_rate"),
                                B4_B0=paired([r for r in anc if r["comp"] == c], "B4", "B0", "success_rate"))
                        for c in ("drogued", "undrogued", "mixed")},
               cells={})
    for r in rows:
        k = f"{r['planner']}|{r['belief']}"
        out["cells"].setdefault(k, []).append(r)
    out["cells"] = {k: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                            ttd_all=float(np.mean([x["ttd_all"] for x in v])), all_found=float(np.mean([x["all_found"] for x in v])))
                    for k, v in sorted(out["cells"].items())}
    out["outside_at_start"] = float(np.mean([r["outside_at_start"] for r in rows]))
    return out


def unlock_check(n):
    out = ROOT / "results/e1"
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "UNLOCK.json"
    if lock.exists():
        raise SystemExit("LASER already unlocked (results/e1/UNLOCK.json); refusing to unlock again")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    dirty = git("status", "--porcelain", "--", "src", "scripts", "configs")
    if dirty:
        raise SystemExit("commit src/, scripts/, configs/ before unlocking:\n" + dirty)
    if not git("log", "-1", "--format=%H", "--", "configs/e1_frozen_plan.json"):
        raise SystemExit("frozen plan is not committed")
    lock.write_text(json.dumps(dict(utc=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z", git_head=git("rev-parse", "HEAD"),
                                    plan_sha256=sha(PLAN_PATH), clusters=n), indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--unlock", action="store_true")
    a = ap.parse_args()
    if a.dry_run == a.unlock:
        ap.error("exactly one of --dry-run / --unlock")
    setup = json.loads((ROOT / "results/pilot/setup.json").read_text())
    if a.dry_run:
        out = ROOT / "results/e1_dryrun"
        out.mkdir(parents=True, exist_ok=True)
        fields("glad")  # load before forking: workers inherit it
        eps = P.episodes(P.read_glad(), fields("glad")["cur"])[:2]
        for e in eps:
            e.update(target_class=[0, 0, 0], comp="drogued")
        model_kw = dict(setup["model"], class_lam_offset=PLAN["model"]["class_lam_offset"])
        jobs = jobs_for(eps, model_kw, "glad", 2, 2)
    else:
        cl = select_clusters()
        out = unlock_check(len(cl))
        fields("laser")  # load before forking: workers inherit it
        tracks = read_laser(sorted({i for c in cl for i in c["ids"]}))
        eps = build(cl, tracks, fields("laser")["cur"], setup["model"]["sigma0_m"])
        sig_eps = float(np.sqrt(np.mean([e["sep_var_m2"] for e in eps])))
        model_kw = dict(setup["model"], sigma_eps_m=sig_eps, class_lam_offset=PLAN["model"]["class_lam_offset"])
        d = PLAN["dataset"]
        jobs = jobs_for(eps, model_kw, "laser", d["n_confirm"], d["n_desc"])
        (out / "setup.json").write_text(json.dumps(dict(model=model_kw, n_episodes=len(eps), n_jobs=len(jobs),
                                                        episodes=[{k: e[k] for k in ("index", "day", "t0_utc", "ids", "comp", "r0_km", "mu0_lonlat")} for e in eps]), indent=1))
    print("jobs", len(jobs), flush=True)
    rows, t0 = [], time.time()
    with Pool(int(os.environ.get("E1_PROCS", "8"))) as p, open(out / "runs.jsonl", "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    summ = analyse(rows)
    summ["runtime_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ("H1", "secondary", "outside_at_start", "runtime_s")}, indent=2))
