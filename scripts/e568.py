"""E5 (heterogeneity), E6 (particle budget), E8 (robustness and cost), as frozen in configs/e568_frozen_plan.json.
Descriptive only. E568_DRY=1: 1 episode per cell (results/e568_dryrun). E568_PARTS=e5s,e5l,e6,e8,cost selects parts.
Writes results/e568/{runs.jsonl, summary.json}."""
import dataclasses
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

PLAN = json.loads((ROOT / "configs/e568_frozen_plan.json").read_text())
DRY = os.environ.get("E568_DRY") == "1"
PARTS = os.environ.get("E568_PARTS", "e5s,e5l,e6,e8,cost").split(",")
BOOT_SEED = 20261105
_D = {}


def tier_s_data():
    if "pool" not in _D:
        from sbsar import tier_s
        pool, wind, rows = tier_s.load()
        _D.update(pool=pool, wind=wind, rows=rows)
    return _D


def make(label, model_kw, **extra):
    from sbsar.belief.backward import BackwardReseedPF
    from sbsar.belief.ensemble import EnsembleMixPF
    from sbsar.belief.spb import IncidentModel, NestedPF
    base = label.split("-")[0]
    spec = dict(PLAN["beliefs"][base])
    cls, mk = spec.pop("cls"), dict(model_kw)
    if "sigma_nu" in spec:
        mk["sigma_nu"] = spec.pop("sigma_nu")
    mk["class_lam_offset"] = tuple(mk.get("class_lam_offset", (0.0,)))
    if label.endswith("-noclass"):
        mk["class_lam_offset"] = (0.0, 0.0)
    spec.update(extra)
    model = IncidentModel(**mk)
    if cls == "NestedPF":
        return NestedPF(spec.pop("mode"), model, name=label, **spec)
    if cls == "BackwardReseedPF":
        return BackwardReseedPF(model, **spec)
    return EnsembleMixPF(model, **spec)


def drive(env, belief, seed, timing=False):
    from sbsar.policies import make_planner
    obs, info = env.reset(seed)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    ms = []
    while not env.done:
        a = pl.act(obs, env.cfg)
        t0 = time.perf_counter()
        obs, _, _, _, info = env.step(a)
        if timing:
            ms.append(1000 * (time.perf_counter() - t0))
    return info, ms


def result(cell, rep, scen, label, env, info, **kw):
    return dict(part=cell.split("-")[0], cell=cell, rep=rep, scenario=scen, belief=label,
                success_rate=info["success_rate"], ttd_all=info["ttd_all"], all_found=bool(env.found.all()),
                outside_at_start=info["outside_at_start"], **kw)


# ---- E5 Tier S --------------------------------------------------------------------------------------------------
def run_e5s(job):
    import torch
    from sbsar import tier_s
    from sbsar.belief.spb import IncidentModel
    torch.set_num_threads(1)
    cell, r, label = job
    d, P5 = tier_s_data(), PLAN["E5_tier_s"]
    row = d["rows"][r % len(d["rows"])]
    truth = IncidentModel(class_lam_offset=(0.0, cell["offset"]))
    belief = make(label, dict(class_lam_offset=(0.0, cell["offset"])))
    env = tier_s.TierSEnv(d["pool"].field, d["wind"], row["origin_lonlat"], row["start_utc"], P5["delay_h"] * 3600.0,
                          d["pool"].cfg, truth=truth, belief=belief, truth_class=cell["truth_class"],
                          class_known=cell["class_known"])
    info, _ = drive(env, belief, 1020000 + r)
    return result(cell["id"], r, row["id"], label, env, info)


# ---- E5 LASER and E8 ----------------------------------------------------------------------------------------------
def laser_e5_clusters():
    d = E.PLAN["dataset"]
    f = d["filter"]
    cl = [c for c in map(json.loads, open(ROOT / d["clusters_file"])) if c["G"] == f["G"] and c["D"] == f["D"] and c["r0"] <= f["r0_max_km"]]
    rng = np.random.default_rng(BOOT_SEED)
    out = [c for c in cl if c["comp"] == "mixed"]
    for comp in ("undrogued", "drogued"):
        sub = [c for c in cl if c["comp"] == comp]
        out += [sub[i] for i in sorted(rng.choice(len(sub), 200, replace=False))]
    return out


def run_laser(job):
    import torch
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    cell, ep, label, model_kw, cond = job
    f = E.fields("laser")
    belief = make(label, model_kw)
    cfg = f["cfg"] if "detection_p" not in cond else dataclasses.replace(f["cfg"], detection_p=cond["detection_p"])
    if "lkp_offset_m" in cond:
        from peva_sim.real_env import LocalFrame
        fr = LocalFrame(np.asarray(ep["mu0_lonlat"], float), 40000.0)
        a = np.random.default_rng(BOOT_SEED + ep["index"]).uniform(0, 2 * np.pi)
        ep = dict(ep, mu0_lonlat=fr.inverse(fr.project(np.asarray(ep["mu0_lonlat"], float)) +
                                            cond["lkp_offset_m"] * np.array([np.cos(a), np.sin(a)])).tolist())
    env = TierREnv(f["cur"], f["wind"], ep, cfg, belief=belief, alt_currents=[(f["glorys"], f["shift"])],
                   report_drop=cond.get("report_drop", 0.0), identity_known=cond.get("identity_known", True))
    info, _ = drive(env, belief, E.EVAL_SEED + ep["index"])
    return result(cell, ep["index"], ep["day"], label, env, info, comp=ep["comp"])


# ---- E6 -----------------------------------------------------------------------------------------------------------
def nms_peaks(env, values, K=3):
    """Grid indices of the anchor's K NMS peaks (same exclusion as peva_sim.formal_mappo.pvf_anchor_directions)."""
    c = env.cfg
    pts, v = np.asarray(env.grid, float), np.asarray(values, float).copy()
    exc = max(1.5 * c.sensing_m, c.region_m / c.grid_side)
    idx = []
    for _ in range(K):
        i = int(np.argmax(v))
        idx.append(i)
        v *= 1 - np.exp(-np.sum((pts - pts[i]) ** 2, 1) / (2 * exc ** 2))
    return np.array(idx)


def harm(env, ref_values):
    """Primary (amended 2026-11-05, before the full run): value captured by the cell's peaks on the reference field,
    q = sum V_ref(cell peaks) / sum V_ref(ref peaks); harmful if q < 0.9. Secondary (as first registered): max
    Hungarian-matched peak distance, harmful if > r_s."""
    from scipy.optimize import linear_sum_assignment
    V = np.asarray(ref_values, float)
    a, b = nms_peaks(env, env.pvf()), nms_peaks(env, V)
    q = float(V[a].sum() / max(V[b].sum(), 1e-300))
    pts = np.asarray(env.grid, float)
    D = np.linalg.norm(pts[a][:, None] - pts[b][None], axis=-1)
    r, c = linear_sum_assignment(D)
    hd = float(D[r, c].max())
    return dict(value_ratio=q, harmful=bool(q < 0.9), harm_dist_m=hd, harmful_dist=bool(hd > env.cfg.sensing_m))


def _e6_env(r, belief):
    from sbsar import tier_s
    from sbsar.belief.spb import IncidentModel
    d = tier_s_data()
    row = d["rows"][r % len(d["rows"])]
    env = tier_s.TierSEnv(d["pool"].field, d["wind"], row["origin_lonlat"], row["start_utc"],
                          PLAN["E6"]["delay_h"] * 3600.0, d["pool"].cfg, truth=IncidentModel(sigma_nu=0.0), belief=belief)
    return env, row


def _e6_model(mode):
    from sbsar.belief.spb import IncidentModel
    return IncidentModel(sigma_nu=0.005 if mode == "shared" else 0.0)


def run_e6_ref(job):
    """Reference value field at t = 0 (204800 particles per target), once per (mode, episode)."""
    import torch
    from sbsar.belief.spb import NestedPF
    torch.set_num_threads(1)
    mode, r = job
    rkw = dict(M=256, N=800, n_mh=10) if mode == "shared" else dict(n_flat=204800)
    env, _ = _e6_env(r, NestedPF(mode, _e6_model(mode), name="ref", **rkw))
    env.reset(1010000 + r)
    return mode, r, env.pvf().tolist()


def run_e6(job):
    import torch
    from sbsar.belief.spb import NestedPF
    torch.set_num_threads(1)
    cell, r, spec, ref_values = job
    kw = dict(M=spec["M"], N=spec["N"], n_mh=10) if spec["mode"] == "shared" else dict(n_flat=spec["n_flat"])
    belief = NestedPF(spec["mode"], _e6_model(spec["mode"]), name=cell, rqmc=spec.get("rqmc", False), **kw)
    env, row = _e6_env(r, belief)
    seed = 1010000 + r
    env.reset(seed)
    h = harm(env, ref_values)
    t0 = time.time()
    info, _ = drive(env, belief, seed)
    return result(cell, r, row["id"], spec["label"], env, info, wall_s=round(time.time() - t0, 1), **h)


def e6_jobs(n):
    P6, jobs = PLAN["E6"], []
    for M in P6["B4_grid"]["M"]:
        for N in P6["B4_grid"]["N"]:
            jobs.append((f"e6-B4-M{M}-N{N}", dict(mode="shared", M=M, N=N, label="B4")))
    for M, N in P6["B4_rqmc"]:
        jobs.append((f"e6-B4rqmc-M{M}-N{N}", dict(mode="shared", M=M, N=N, rqmc=True, label="B4-rqmc")))
    for nf in P6["B0_flat"]:
        jobs.append((f"e6-B0-n{nf}", dict(mode="fixed", n_flat=nf, label="B0")))
    for nf in P6["B0_rqmc"]:
        jobs.append((f"e6-B0rqmc-n{nf}", dict(mode="fixed", n_flat=nf, rqmc=True, label="B0-rqmc")))
    return [(c, r, s) for c, s in jobs for r in range(n)]


# ---- cost ---------------------------------------------------------------------------------------------------------
def run_cost(eps, model_kw):
    from sbsar.tier_r import TierREnv
    f = E.fields("laser")
    out = {}
    for label, extra in [(b, {}) for b in ("B0", "B1", "B2", "B3", "B4", "B6", "B7")] + [("B4-M128N128", dict(M=128, N=128))]:
        ms = []
        for ep in eps:
            belief = make(label.split("-M")[0], model_kw, **extra)
            env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief, alt_currents=[(f["glorys"], f["shift"])])
            _, t = drive(env, belief, E.EVAL_SEED + ep["index"], timing=True)
            ms += t
        out[label] = dict(mean_ms=float(np.mean(ms)), p95_ms=float(np.percentile(ms, 95)), steps=len(ms))
        print("cost", label, out[label], flush=True)
    return out


def dispatch(job):
    name, args = job
    return globals()[name](args)


# ---- analysis ------------------------------------------------------------------------------------------------------
def paired(rows, cell, a, b, B=2000):
    by = {}
    for x in rows:
        if x["cell"] == cell:
            by.setdefault((x["rep"], x["scenario"]), {})[x["belief"]] = x["success_rate"]
    pr = [(s, v[a] - v[b]) for (r, s), v in by.items() if a in v and b in v]
    if not pr:
        return None
    g = sorted({s for s, _ in pr})
    s = np.array([sum(x for t, x in pr if t == k) for k in g])
    n = np.array([sum(1 for t, _ in pr if t == k) for k in g])
    w = np.random.default_rng(BOOT_SEED).multinomial(len(g), np.full(len(g), 1 / len(g)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                n=int(n.sum()), n_groups=len(g))


def analyse(rows):
    out = dict(cells={}, contrasts={})
    for c in sorted({x["cell"] for x in rows}):
        sub = [x for x in rows if x["cell"] == c]
        out["cells"][c] = {b: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                                   ttd_all=float(np.mean([x["ttd_all"] for x in v])),
                                   outside=float(np.mean([x["outside_at_start"] for x in v])),
                                   **({"harmful_rate": float(np.mean([x["harmful"] for x in v])),
                                       "value_ratio_median": float(np.median([x["value_ratio"] for x in v])),
                                       "value_ratio_mean": float(np.mean([x["value_ratio"] for x in v])),
                                       "harmful_dist_rate": float(np.mean([x["harmful_dist"] for x in v])),
                                       "harm_dist_median_m": float(np.median([x["harm_dist_m"] for x in v])),
                                       "wall_s_mean": float(np.mean([x["wall_s"] for x in v]))} if "harmful" in v[0] else {}))
                           for b in sorted({x["belief"] for x in sub}) for v in [[x for x in sub if x["belief"] == b]]}
        bs = {x["belief"] for x in sub}
        pairs = [(a, b) for a, b in (("B4", "B0"), ("B3", "B0"), ("B4", "B2"), ("B3", "B2"), ("B4", "B3"), ("B4", "B1"),
                                     ("B3", "B1"), ("B4", "B4-noclass"), ("B3", "B3-noclass")) if a in bs and b in bs]
        out["contrasts"][c] = {f"{a}-{b}": paired(rows, c, a, b) for a, b in pairs}
    return out


if __name__ == "__main__":
    out_dir = ROOT / ("results/e568_dryrun" if DRY else "results/e568")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not DRY:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    t_start = time.time()
    model_kw = json.loads((ROOT / "results/e1/setup.json").read_text())["model"]
    jobs = []
    if "e5s" in PARTS or "e6" in PARTS:
        tier_s_data()
    if any(p in PARTS for p in ("e5l", "e8", "cost")):
        E.fields("laser")
    if "e5s" in PARTS:
        P5 = PLAN["E5_tier_s"]
        jobs += [(run_e5s, (c, r, b)) for c in P5["cells"] for r in range(1 if DRY else P5["n"]) for b in P5["beliefs"]]
    if "e5l" in PARTS:
        cl = laser_e5_clusters()
        if DRY:
            cl = [next(c for c in cl if c["comp"] == comp) for comp in ("mixed", "undrogued", "drogued")]
        eps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), E.fields("laser")["cur"], model_kw["sigma0_m"])
        jobs += [(run_laser, ("e5l-" + e["comp"], e, b, model_kw, {})) for e in eps for b in PLAN["E5_laser"]["beliefs"]]
    if "e8" in PARTS or "cost" in PARTS:
        cl8 = E.select_clusters()[:2 if DRY else 200]
        eps8 = E.build(cl8, E.read_laser(sorted({i for c in cl8 for i in c["ids"]})), E.fields("laser")["cur"], model_kw["sigma0_m"])
    if "e8" in PARTS:
        jobs += [(run_laser, (c["id"], e, b, model_kw, c)) for c in PLAN["E8"]["conditions"] for e in eps8 for b in PLAN["E8"]["beliefs"]]
    print("jobs", len(jobs), flush=True)
    rows = []
    with Pool(int(os.environ.get("E568_PROCS", "8"))) as p, open(out_dir / "runs.jsonl", "w") as fh:
        if "e6" in PARTS:  # references first (once per mode and episode), then the E6 cells use them
            n6 = 1 if DRY else PLAN["E6"]["n"]
            refs = {(m, r): v for m, r, v in p.imap_unordered(run_e6_ref, [(m, r) for m in ("shared", "fixed") for r in range(n6)])}
            print("E6 references", len(refs), round(time.time() - t_start), "s", flush=True)
            jobs = [(run_e6, (c, r, s, refs[(s["mode"], r)])) for c, r, s in e6_jobs(n6)] + jobs
            print("jobs incl. E6", len(jobs), flush=True)
        for x in p.imap_unordered(dispatch, [(j[0].__name__, j[1]) for j in jobs], chunksize=1):
            fh.write(json.dumps(x) + "\n")
            fh.flush()
            rows.append(x)
    summ = analyse(rows)
    if "cost" in PARTS:
        summ["cost"] = run_cost(eps8[:2 if DRY else 20], model_kw)
        summ["cost_note"] = "single process; run after the pool finished (server otherwise idle unless noted)"
    summ["runtime_s"] = round(time.time() - t_start, 1)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "cells"}, indent=1)[:6000])
