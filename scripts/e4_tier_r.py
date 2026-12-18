"""E4 descriptive (02 sec 6.5): transfer after the first detection on recorded clusters, B4 + anchor.
GLAD: the 151 pilot episodes; LASER: the first 200 E1 confirmatory episodes (already unlocked; no re-unlock).
Prediction per dataset: rho_hat from the dataset's gate-0 style kappa table (aux variant: from the centroid, so the
initial separation is in I) at T = delay + mean event time, plus sigma0^2 in S; R = (50 m)^2.
Writes results/e4/tier_r.json."""
import csv
import json
import os
import pathlib
import sys
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
import numpy as np  # noqa: E402

import e1_laser as E  # noqa: E402
import pilot_glad as P  # noqa: E402

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0/results")
KAPPA = {"glad": G0 / "gate0_v1/kappa_table.csv", "laser": G0 / "kappa_laser_v1/kappa_table.csv"}
R = 50.0 ** 2
_EP = {}


def episodes(key):
    if key not in _EP:
        if key == "glad":
            E.fields("glad")
            eps = P.episodes(P.read_glad(), E.fields("glad")["cur"])
            for e in eps:
                e.update(target_class=[0, 0, 0], comp="drogued")
            model = dict(json.loads((ROOT / "results/pilot/setup.json").read_text())["model"],
                         class_lam_offset=E.PLAN["model"]["class_lam_offset"])
        else:
            E.fields("laser")
            cl = E.select_clusters()[:200]
            eps = E.build(cl, E.read_laser(sorted({i for c in cl for i in c["ids"]})), E.fields("laser")["cur"], 2000.0)
            model = json.loads((ROOT / "results/e1/setup.json").read_text())["model"]
        _EP[key] = (eps, model)
    return _EP[key]


def run(job):
    import torch
    from sbsar.policies import make_planner
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    key, i = job
    eps, model = episodes(key)
    ep = eps[i]
    f = E.fields(key)
    belief = E.make_belief("B4", model)
    env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief, alt_currents=[(f["glorys"], f["shift"])])
    obs, _ = env.reset((P.SEED_EVAL if key == "glad" else E.EVAL_SEED) + ep["index"])
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    event = None
    while not env.done:
        obs, *_ = env.step(pl.act(obs, env.cfg))
        if event is None and belief.transfers:
            tr, truth = belief.transfers[0], env.targets
            event = dict(t=tr["t"], e_before=sum(float(np.sum((np.array(v) - truth[int(g)]) ** 2)) for g, v in tr["before"].items()),
                         e_after=sum(float(np.sum((np.array(v) - truth[int(g)]) ** 2)) for g, v in tr["after"].items()))
    return dict(dataset=key, index=ep["index"], delay_s=ep["delay_s"], comp=ep.get("comp", "drogued"), event=event)


def predicted(key, T_h, sigma0):
    tab = [r for r in csv.DictReader(open(KAPPA[key])) if r["variant"] == "aux" and r["G"] == "3" and r["rbin"] == "r<=2"]
    d = np.array([float(r["D"]) for r in tab])
    o = np.argsort(d)
    S = float(np.exp(np.interp(T_h, d[o], np.log([float(tab[k]["S_km2"]) for k in o])))) * 1e6 + sigma0 ** 2
    I = float(np.exp(np.interp(T_h, d[o], np.log([float(tab[k]["I_km2"]) for k in o])))) * 1e6
    return dict(T_h=T_h, S_m2=S, I_m2=I, kappa=S / (S + I), rho_hat=S * S / ((S + I) * (S + I + R)))


if __name__ == "__main__":
    for k in ("glad", "laser"):
        episodes(k)
    jobs = [("glad", i) for i in range(len(_EP["glad"][0]))] + [("laser", i) for i in range(200)]
    with Pool(int(os.environ.get("E4R_PROCS", "7"))) as p:
        rows = p.map(run, jobs, chunksize=1)
    out = {}
    for key, sub in (("glad-6h", [r for r in rows if r["dataset"] == "glad" and r["delay_s"] == 21600]),
                     ("glad-12h", [r for r in rows if r["dataset"] == "glad" and r["delay_s"] == 43200]),
                     ("laser-12h-drogued", [r for r in rows if r["dataset"] == "laser" and r["comp"] == "drogued"]),
                     ("laser-12h-all", [r for r in rows if r["dataset"] == "laser"])):
        ev = [r["event"] for r in sub if r["event"]]
        if not ev:
            continue
        T_h = sub[0]["delay_s"] / 3600 + np.mean([e["t"] for e in ev]) / 3600
        b, a = sum(e["e_before"] for e in ev), sum(e["e_after"] for e in ev)
        out[key] = dict(n_episodes=len(sub), n_events=len(ev), reduction=1 - a / b,
                        **predicted(key.split("-")[0], T_h, 2000.0))
    (ROOT / "results/e4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/e4/tier_r.json").write_text(json.dumps(dict(points=out, rows=rows), indent=1))
    print(json.dumps(out, indent=1))
