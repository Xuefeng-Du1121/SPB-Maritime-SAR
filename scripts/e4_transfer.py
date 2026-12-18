"""E4 on Tier S: transfer after the first detection vs Proposition 1 (H4), as frozen in configs/e4_frozen_plan.json.
E4_DRY=1: 2 episodes per cell and belief, 2 draws per scenario (smoke run, results/e4_dryrun)."""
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

PLAN = json.loads((ROOT / "configs/e4_frozen_plan.json").read_text())
DRY = os.environ.get("E4_DRY") == "1"
N_EP, N_MC = (2, 2) if DRY else (PLAN["n_per_cell"], 25)
DELAY = PLAN["delay_h"] * 3600.0
R = 50.0 ** 2
_D = {}


def data():
    if not _D:
        from sbsar import tier_s
        pool, wind, rows = tier_s.load()
        _D.update(pool=pool, wind=wind, rows=rows)
    return _D


def model_of(cell):
    from sbsar.belief.spb import IncidentModel
    return IncidentModel(**{k: cell[k] for k in ("sigma_eps_m", "sigma0_m", "sigma_b_mps") if k in cell})


def episode(job):
    import torch
    from sbsar import tier_s
    from sbsar.belief.spb import NestedPF
    from sbsar.policies import make_planner
    torch.set_num_threads(1)
    cell, label, r = job
    d = data()
    row = d["rows"][r % len(d["rows"])]
    m = model_of(cell)
    spec = dict(PLAN["beliefs"][label])
    spec.pop("role")
    mode = spec.pop("mode")
    belief = NestedPF(mode, dataclasses.replace(m, sigma_nu=spec.pop("sigma_nu")), name=label, **spec)
    env = tier_s.TierSEnv(d["pool"].field, d["wind"], row["origin_lonlat"], row["start_utc"], DELAY, d["pool"].cfg,
                          truth=m, belief=belief)
    obs, info = env.reset(1000000 + r)
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    event = None
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
        if event is None and belief.transfers:
            tr = belief.transfers[0]
            truth = env.targets  # evaluation only (outside belief code)
            eb = sum(float(np.sum((np.array(v) - truth[int(g)]) ** 2)) for g, v in tr["before"].items())
            ea = sum(float(np.sum((np.array(v) - truth[int(g)]) ** 2)) for g, v in tr["after"].items())
            event = dict(t=tr["t"], found=tr["found"], n_remaining=len(tr["before"]), e_before=eb, e_after=ea)
    return dict(cell=cell["id"], belief=label, rep=r, scenario=row["id"], event=event,
                success_rate=info["success_rate"], outside_at_start=info["outside_at_start"])


def mc(job):
    """Truth positions at T for one scenario: (draws, G, 2)."""
    from sbsar import tier_s
    from sbsar.belief.spb import NestedPF
    cell, si, T = job
    d = data()
    row = d["rows"][si]
    m = model_of(cell)
    T = d["pool"].cfg.dt_s * round(T / d["pool"].cfg.dt_s)
    env = tier_s.TierSEnv(d["pool"].field, d["wind"], row["origin_lonlat"], row["start_utc"], T, d["pool"].cfg,
                          truth=m, belief=NestedPF("fixed", m, n_flat=8))
    X = []
    for k in range(N_MC):
        env.reset(2000000 + 1000 * si + k)
        X.append(env.targets.copy())
    return cell["id"], si, np.array(X).tolist()


def s_and_i(blocks):
    """Per-axis S (shared) and I (individual) pooled over scenarios; blocks: list of (draws, G, 2)."""
    V, I = [], []
    for X in blocks:
        X = np.asarray(X)
        G = X.shape[1]
        within = ((X - X.mean(1, keepdims=True)) ** 2).sum(1) / (G - 1)  # (draws, 2)
        I.append(within.mean())
        V.append(X.mean(1).var(axis=0, ddof=1).mean())
    I, V = float(np.mean(I)), float(np.mean(V))
    return V - I / 3.0, I


def reductions(rows, cells, rng=None):
    out = {}
    for c in cells:
        ev = [x for x in rows if x["cell"] == c and x["event"]]
        if rng is not None:
            scen = sorted({x["scenario"] for x in ev})
            pick = rng.choice(len(scen), len(scen))
            ev = [x for i in pick for x in ev if x["scenario"] == scen[i]]
        b, a = sum(x["event"]["e_before"] for x in ev), sum(x["event"]["e_after"] for x in ev)
        out[c] = 1 - a / b if b > 0 else float("nan")
    return out


def analyse(rows, pred):
    cells = [c["id"] for c in PLAN["cells"]]
    x = np.array([pred[c]["rho_hat"] for c in cells])
    res = {}
    for lab in PLAN["beliefs"]:
        sub = [r for r in rows if r["belief"] == lab]
        red = reductions(sub, cells)
        y = np.array([red[c] for c in cells])
        slope, icpt = np.polyfit(x, y, 1)
        rng = np.random.default_rng(PLAN["seeds"]["bootstrap"])
        boot = []
        for _ in range(2000):
            yb = np.array([reductions(sub, [c], rng)[c] for c in cells])
            boot.append(np.polyfit(x, yb, 1)[0])
        boot = np.array(boot)
        ci90, ci95 = np.quantile(boot, [.05, .95]).tolist(), np.quantile(boot, [.025, .975]).tolist()
        p_tost = max((np.sum(boot <= 0.8) + 1) / 2001, (np.sum(boot >= 1.25) + 1) / 2001)
        res[lab] = dict(slope=float(slope), intercept=float(icpt), ci90=ci90, ci95=ci95, p_tost=float(p_tost),
                        equivalent=bool(ci90[0] > 0.8 and ci90[1] < 1.25), ci95_contains_1=bool(ci95[0] <= 1 <= ci95[1]),
                        cells={c: dict(reduction=red[c], rho_hat=pred[c]["rho_hat"], kappa=pred[c]["kappa"],
                                       n_events=sum(1 for r in sub if r["cell"] == c and r["event"])) for c in cells})
    return dict(H4=res["B4"], B3=res["B3"], prediction=pred)


if __name__ == "__main__":
    out_dir = ROOT / ("results/e4_dryrun" if DRY else "results/e4")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not DRY:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("commit src/, scripts/, configs/ first:\n" + dirty)
    data()
    t0 = time.time()
    jobs = [(c, b, r) for c in PLAN["cells"] for b in PLAN["beliefs"] for r in range(N_EP)]
    print("episodes", len(jobs), flush=True)
    with Pool(int(os.environ.get("E4_PROCS", "8"))) as p:
        rows = []
        with open(out_dir / "episodes.jsonl", "w") as fh:
            for x in p.imap_unordered(episode, jobs, chunksize=1):
                fh.write(json.dumps(x) + "\n")
                fh.flush()
                rows.append(x)
        t_ev = {c["id"]: float(np.mean([x["event"]["t"] for x in rows if x["cell"] == c["id"] and x["belief"] == "B4" and x["event"]] or [0.0]))
                for c in PLAN["cells"]}
        mjobs = [(c, si, DELAY + t_ev[c["id"]]) for c in PLAN["cells"] for si in range(len(data()["rows"]))]
        blocks = {}
        for cid, si, X in p.imap_unordered(mc, mjobs, chunksize=1):
            blocks.setdefault(cid, []).append(X)
    pred = {}
    for c in PLAN["cells"]:
        S, I = s_and_i(blocks[c["id"]])
        pred[c["id"]] = dict(T_s=DELAY + t_ev[c["id"]], S_m2=S, I_m2=I, kappa=S / (S + I),
                             rho_hat=S * S / ((S + I) * (S + I + R)))
    summ = analyse(rows, pred)
    summ["runtime_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ("H4", "runtime_s")}, indent=2))
