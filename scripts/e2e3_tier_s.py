"""E2 (sharing mechanism, H2) and E3 (dose-response, H3) on Tier S, as frozen in configs/e2e3_frozen_plan.json.
E2E3_DRY=1: one episode per cell and belief (smoke run, results/e2e3_dryrun). Otherwise requires src/, scripts/,
configs/ committed, then writes results/e2e3/{runs.jsonl, summary.json}."""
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
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
import numpy as np  # noqa: E402

PLAN = json.loads((ROOT / "configs/e2e3_frozen_plan.json").read_text())
SEED_BASE = {"E2": 980000, "E3": 990000}
BOOT_SEED = 20261028
_D = {}


def data():
    if not _D:
        from sbsar import tier_s
        pool, wind, rows = tier_s.load()
        start = pool.field.time[0]
        _D.update(pool=pool, wind=wind, rows=rows, persist=[r for r in rows if r["start_utc"] - 2 * 86400 >= start])
    return _D


def run(job):
    import torch
    from sbsar import tier_s
    from sbsar.belief.spb import IncidentModel, NestedPF
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    cell, r, label = job
    d = data()
    rows = d["persist"] if cell.get("persist_rows") else d["rows"]
    row = rows[r % len(rows)]
    G, delay_s = cell.get("G", 3), cell["delay_h"] * 3600.0
    cfg = dataclasses.replace(d["pool"].cfg, n_targets=G)
    if delay_s >= 24 * 3600:
        cfg = dataclasses.replace(cfg, region_m=80000.0, grid_side=40)
    over = {k: cell[k] for k in ("sigma_b_mps", "sigma0_m") if k in cell}
    model = IncidentModel(**over)
    spec = dict(PLAN["beliefs"][label])
    mode = spec.pop("mode")
    belief = NestedPF(mode, dataclasses.replace(model, sigma_nu=spec.pop("sigma_nu", 0.0)), name=label, **spec)
    lag = cell["lag_d"] * 86400.0 if "lag_d" in cell else None
    env = tier_s.TierSEnv(d["pool"].field, d["wind"], row["origin_lonlat"], row["start_utc"], delay_s, cfg,
                          truth=model, belief=belief, forecast_lag_s=lag)
    t0 = time.time()
    obs, info = env.reset(SEED_BASE[cell["exp"]] + r)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    return dict(cell=cell["id"], rep=r, scenario=row["id"], belief=label, success_rate=info["success_rate"],
                ttd_all=info["ttd_all"], all_found=bool(env.found.all()), outside_at_start=info["outside_at_start"],
                wall_s=round(time.time() - t0, 1), diag=belief.diagnostics())


def _grouped(rows, cell, a, b):
    by = {}
    for x in rows:
        if x["cell"] == cell:
            by.setdefault((x["rep"], x["scenario"]), {})[x["belief"]] = x["success_rate"]
    pairs = [(s, v[a] - v[b]) for (r, s), v in by.items() if a in v and b in v]
    scen = sorted({s for s, _ in pairs})
    return scen, np.array([sum(x for t, x in pairs if t == s) for s in scen]), np.array([sum(1 for t, _ in pairs if t == s) for s in scen])


def paired(rows, cell, a, b, B=2000):
    scen, s, n = _grouped(rows, cell, a, b)
    if not len(scen):
        return None
    w = np.random.default_rng(BOOT_SEED).multinomial(len(scen), np.full(len(scen), 1 / len(scen)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p_one_sided=float((np.sum(boot <= 0) + 1) / (B + 1)), n=int(n.sum()), n_scenarios=len(scen))


def did(rows, B=2000):
    """(B4 - B0)|24 h - (B4 - B0)|2 h, scenarios resampled jointly (same scenario set in both cells)."""
    s24, a24, n24 = _grouped(rows, "e3-d24", "B4", "B0")
    s2, a2, n2 = _grouped(rows, "e3-d2", "B4", "B0")
    if not len(s24) or s24 != s2:
        return None
    w = np.random.default_rng(BOOT_SEED).multinomial(len(s24), np.full(len(s24), 1 / len(s24)), size=B)
    boot = (w @ a24) / (w @ n24) - (w @ a2) / (w @ n2)
    est = a24.sum() / n24.sum() - a2.sum() / n2.sum()
    return dict(mean=float(est), gain_24h=float(a24.sum() / n24.sum()), gain_2h=float(a2.sum() / n2.sum()),
                ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p_one_sided=float((np.sum(boot <= 0) + 1) / (B + 1)), n_per_cell=int(n24.sum()), n_scenarios=len(s24))


def analyse(rows):
    out = dict(H2=paired(rows, "e2-G3-d12", "B4", "B2"), H3=did(rows), cells={}, contrasts={}, entropy={})
    for c in PLAN["cells"]:
        cid = c["id"]
        out["cells"][cid] = {b: dict(n=len(v), success_rate=float(np.mean([x["success_rate"] for x in v])),
                                     ttd_all=float(np.mean([x["ttd_all"] for x in v])),
                                     outside=float(np.mean([x["outside_at_start"] for x in v])))
                             for b in c["beliefs"] for v in [[x for x in rows if x["cell"] == cid and x["belief"] == b]] if v}
        bs = c["beliefs"]
        pairs = [("B4", "B2"), ("B3", "B2"), ("B4", "B3")] if "B2" in bs else [("B4", "B0"), ("B5", "B0"), ("B5", "B4")]
        out["contrasts"][cid] = {f"{a}-{b}": paired(rows, cid, a, b) for a, b in pairs}
        for b in bs:
            v = [x["diag"] for x in rows if x["cell"] == cid and x["belief"] == b and "dH_pos" in x["diag"]]
            if v:
                out["entropy"][f"{cid}|{b}"] = dict(dH_pos=float(np.mean([x["dH_pos"] for x in v])),
                                                    dH_neg=float(np.mean([x["dH_neg"] for x in v])))
    for k in ("H2", "H3"):
        if out[k]:
            out[k]["bonferroni_0.0125"] = bool(out[k]["p_one_sided"] <= 0.0125 and out[k]["ci"][0] > 0)
    return out


if __name__ == "__main__":
    dry = os.environ.get("E2E3_DRY") == "1"
    out_dir = ROOT / ("results/e2e3_dryrun" if dry else "results/e2e3")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not dry:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    data()
    jobs = [(c, r, b) for c in PLAN["cells"] for r in range(1 if dry else c["n"]) for b in c["beliefs"]]
    print("jobs", len(jobs), flush=True)
    rows, t0 = [], time.time()
    with Pool(int(os.environ.get("E2E3_PROCS", "8"))) as p, open(out_dir / "runs.jsonl", "w") as fh:
        for x in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(x) + "\n")
            fh.flush()
            rows.append(x)
    summ = analyse(rows)
    summ["runtime_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ("H2", "H3", "runtime_s")}, indent=2))
