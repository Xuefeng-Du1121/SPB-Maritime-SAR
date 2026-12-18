"""Pilot go/no-go on GLAD dev (02 sec 9.2, execution rules registered 2026-10-26).

Episodes from the gate-0 records (G = 3, r0 <= 2 km, delay 6 / 12 h, one per (delay, t0 day), seed 20261026);
priors fitted on GLAD only; beliefs B0 / B2 / B4 / B5 with the network-free anchor; 3 h or all found.
Writes results/pilot/{setup.json, episodes.jsonl, summary.json}. PILOT_LIMIT=n runs only n episodes (timing)."""
import calendar
import csv
import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0")
GLAD = G0 / "raw/glad/GLAD_15min_filtered.dat"
GLAD_SHA = "08d094f0b2c49f50a760a8717a6636c252f1905c56618f5b08689ad959df282b"
CUR = (G0 / "raw/forcing/multiobs_gom_2012-07-15_2012-10-25.nc", "f1c2897d19b84d286e7a87f657079374ed67a25f59f5381b72df7b8afb74ebae")
WIND = (G0 / "raw/forcing/wind_l4_gom_2012-07-15_2012-10-25.nc", "a689890bbded5b8cd95bdecfa29594570d1b1a5d8723f64242e15115f9c9ed62")
INV = ROOT / "configs/formal-ocean-forcing-inventory-v1.json"
DELAYS, SEED, SIGMA0, SEED_EVAL, TAIL_H = (6, 12), 20261026, 2000.0, 950000, 3
BELIEFS = [("B0", "fixed"), ("B2", "independent"), ("B4", "shared"), ("B5", "oracle")]
KW = dict(M=64, N=32, n_mh=10)
OUT = ROOT / "results/pilot"


def read_glad():
    if hashlib.sha256(GLAD.read_bytes()).hexdigest() != GLAD_SHA:
        raise ValueError("GLAD hash mismatch")
    rows = {}
    with open(GLAD) as fh:
        for line in fh:
            if line.startswith("%") or not line.strip():
                continue
            p = line.split()
            t = calendar.timegm(dt.datetime.strptime(p[1] + " " + p[2][:8], "%Y-%m-%d %H:%M:%S").timetuple())
            t = 900 * int(np.floor(t / 900 + 0.5))  # nearest 15 min, as gate 0 (02 sec 9.1 item 9)
            rows.setdefault(p[0], {})[t] = (float(p[4]), float(p[3]))
    return rows


def fit_priors():
    """(sigma_b, tau_b) by log least squares on S + mean^2 (gate-0 main, G=3, r0<=2); D from I = 2 D delta."""
    tab = [r for r in csv.DictReader(open(G0 / "results/gate0_v1/kappa_table.csv"))
           if r["variant"] == "main" and r["G"] == "3" and r["rbin"] == "r<=2"]
    d = np.array([float(r["D"]) for r in tab]) * 3600.0
    m2 = np.array([float(r["S_km2"]) + 0.5 * (float(r["mean_e_east"]) ** 2 + float(r["mean_e_north"]) ** 2) for r in tab]) * 1e6
    sb, tb = np.meshgrid(np.linspace(0.02, 0.6, 291), np.linspace(1800, 172800, 343), indexing="ij")
    pred = 2 * sb[..., None] ** 2 * tb[..., None] ** 2 * (d / tb[..., None] - 1 + np.exp(-d / tb[..., None]))
    i, j = np.unravel_index(np.argmin(((np.log(pred) - np.log(m2)) ** 2).sum(-1)), sb.shape)
    sel = [r for r in tab if r["D"] in ("6", "12")]
    dd = np.array([float(r["D"]) for r in sel]) * 3600.0
    ii = np.array([float(r["I_km2"]) for r in sel]) * 1e6
    D = float((ii * 2 * dd).sum() / ((2 * dd) ** 2).sum())
    return dict(sigma_b_mps=float(sb[i, j]), tau_b_s=float(tb[i, j]), diffusion_m2s=D,
                fit_points=dict(delay_s=d.tolist(), m2_m2=m2.tolist(), pred_m2=pred[i, j].tolist()))


def episodes(glad, current):
    from peva_sim.real_env import LocalFrame
    recs = [json.loads(l) for l in open(G0 / "results/gate0_v1/records.jsonl")]
    recs = [r for r in recs if r["G"] == 3 and r["D"] in DELAYS and r["r0"] <= 2.0]
    rng = np.random.default_rng(SEED)
    chosen = []
    for D in DELAYS:
        for day in sorted({r["day"] for r in recs if r["D"] == D}):
            c = [r for r in recs if r["D"] == D and r["day"] == day]
            chosen.append(c[int(rng.integers(len(c)))])
    eps = []
    for k, r in enumerate(chosen):
        t0 = calendar.timegm(dt.datetime.fromisoformat(r["t0"]).timetuple())
        K = (r["D"] + TAIL_H) * 4 + 1
        t = t0 + 900.0 * np.arange(K)
        lonlat = np.array([[glad[i][int(x)] for x in t] for i in r["ids"]])  # (G, K, 2); KeyError = gap (must not occur)
        cen = lonlat.mean(0)
        frame = LocalFrame(cen[0], 40000.0)
        e = np.random.default_rng([SEED, k]).normal(0, SIGMA0, 2)
        mu0 = frame.inverse(frame.project(cen[0]) + e)
        xy = frame.project(cen)
        vel = np.gradient(xy, 900.0, axis=0)
        b = vel - current.query(t, cen[:, 1], cen[:, 0])
        delay_s = r["D"] * 3600.0
        sep = frame.project(lonlat[:, 0]) - frame.project(cen[0])
        eps.append(dict(index=k, day=r["day"], t0=r["t0"], ids=r["ids"], r0_km=r["r0"], t0_utc=t0, delay_s=delay_s,
                        mu0_lonlat=mu0.tolist(), t_utc=t.tolist(), lonlat=lonlat.tolist(), sep_var_m2=float(sep.var(axis=0, ddof=1).mean()),
                        oracle=dict(t_rel=(t - t0 - delay_s).tolist(), b=b.tolist(), x0_lonlat=cen[0].tolist())))
    return eps


_w = {}


def _fields():
    if not _w:
        from peva_sim.env import Config
        from sbsar.tier_r import SurfaceField
        _w["cur"] = SurfaceField(CUR[0], "uo", "vo", CUR[1])
        _w["wind"] = SurfaceField(WIND[0], "eastward_wind", "northward_wind", WIND[1])
        _w["cfg"] = Config(**json.loads(INV.read_text())["config"])
    return _w


def run(job):
    import torch
    from sbsar.belief.spb import IncidentModel, NestedPF
    from sbsar.policies import make_planner
    from sbsar.tier_r import TierREnv
    torch.set_num_threads(1)
    ep, label, mode, model_kw = job
    f = _fields()
    model = IncidentModel(**model_kw)
    belief = NestedPF(mode, model, **(KW if mode in ("shared", "independent") else {}))
    env = TierREnv(f["cur"], f["wind"], ep, f["cfg"], belief=belief)
    t0 = time.time()
    obs, info = env.reset(SEED_EVAL + ep["index"])
    pl = make_planner("anchor", env.cfg)
    pl.reset(obs)
    while not env.done:
        obs, _, _, _, info = env.step(pl.act(obs, env.cfg))
    return dict(index=ep["index"], day=ep["day"], delay_h=ep["delay_s"] / 3600, belief=label,
                success_rate=info["success_rate"], ttd_all=info["ttd_all"], all_found=bool(env.found.all()),
                detected_at=[float(v) if np.isfinite(v) else None for v in np.where(env.found, env.detected_at, np.inf)],
                outside_at_start=info["outside_at_start"], wall_s=round(time.time() - t0, 1),
                land=env.current.n_land, clamped=env.current.n_clamped, **belief.diagnostics())


def paired(rows, a, b, key, B=2000, seed=SEED):
    """Mean of (a - b) over episodes, CI by bootstrap over t0 days."""
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["day"]), {})[r["belief"]] = r[key]
    d = [(day, v[a] - v[b]) for (i, day), v in by.items() if a in v and b in v]
    days = sorted({x for x, _ in d})
    s = np.array([sum(v for x, v in d if x == day) for day in days])
    n = np.array([sum(1 for x, _ in d if x == day) for day in days])
    w = np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1 / len(days)), size=B)
    boot = (w @ s) / (w @ n)
    return dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                n_episodes=int(n.sum()), n_days=len(days))


def decide(rows):
    m = lambda lab, k: float(np.mean([r[k] for r in rows if r["belief"] == lab]))  # noqa: E731
    s50, t50 = paired(rows, "B5", "B0", "success_rate"), paired(rows, "B5", "B0", "ttd_all")
    s40, t40 = paired(rows, "B4", "B0", "success_rate"), paired(rows, "B4", "B0", "ttd_all")
    s42 = paired(rows, "B4", "B2", "success_rate")
    t0 = m("B0", "ttd_all")
    out_frac = float(np.mean([r["outside_at_start"] for r in rows if r["belief"] == "B0"]))
    c = dict(
        i=bool(s50["mean"] >= 0.08 or -t50["mean"] / t0 >= 0.15),
        ii=bool((s40["mean"] >= 0.05 and s40["ci"][0] > 0) or (-t40["mean"] / t0 >= 0.15 and t40["ci"][1] < 0)),
        iii=bool(s42["mean"] >= 0.03),
        iv=bool(out_frac <= 0.10))
    return dict(means={lab: dict(success_rate=m(lab, "success_rate"), ttd_all=m(lab, "ttd_all"),
                                 all_found=m(lab, "all_found")) for lab, _ in BELIEFS},
                paired=dict(B5_B0_succ=s50, B5_B0_ttd=t50, B4_B0_succ=s40, B4_B0_ttd=t40, B4_B2_succ=s42),
                ttd_rel_reduction=dict(B5_B0=-t50["mean"] / t0, B4_B0=-t40["mean"] / t0),
                outside_at_start=out_frac, conditions=c)


if __name__ == "__main__":
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    glad = read_glad()
    priors = fit_priors()
    eps = episodes(glad, _fields()["cur"])
    sig_eps = float(np.sqrt(np.mean([e["sep_var_m2"] for e in eps])))
    model_kw = dict(sigma0_m=SIGMA0, sigma_eps_m=sig_eps, sigma_b_mps=priors["sigma_b_mps"], tau_b_s=priors["tau_b_s"],
                    lam_mean=0.0, lam_sd=0.005, phi_mean_deg=0.0, phi_sd_deg=15.0, sigma_nu=0.0,
                    diffusion_m2s=priors["diffusion_m2s"])
    limit = int(os.environ.get("PILOT_LIMIT", "0"))
    use = eps[:limit] if limit else eps
    setup = dict(model=model_kw, priors_fit=priors, n_episodes=len(eps), n_days=len({e["day"] for e in eps}),
                 per_delay={str(D): sum(e["delay_s"] == D * 3600 for e in eps) for D in DELAYS}, belief_kw=KW,
                 episodes=[{k: e[k] for k in ("index", "day", "t0", "ids", "r0_km", "delay_s", "mu0_lonlat")} for e in eps])
    (OUT / ("setup_limit.json" if limit else "setup.json")).write_text(json.dumps(setup, indent=2))
    print(json.dumps({k: setup[k] for k in ("model", "n_episodes", "n_days", "per_delay")}), flush=True)
    jobs = [(e, lab, mode, model_kw) for e in use for lab, mode in BELIEFS]
    rows = []
    name = "episodes_limit.jsonl" if limit else "episodes.jsonl"
    with Pool(int(os.environ.get("PILOT_PROCS", "4"))) as p, open(OUT / name, "w") as fh:
        for r in p.imap_unordered(run, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    if limit:
        for r in sorted(rows, key=lambda x: (x["index"], x["belief"])):
            print(r["index"], r["belief"], r["success_rate"], round(r["ttd_all"], 3), r["wall_s"], "s", r.get("mh_accept"))
        sys.exit()
    summary = dict(decision=decide(rows), by_delay={str(D): decide([r for r in rows if r["delay_h"] == D]) for D in DELAYS},
                   runtime_s=round(time.time() - t_start, 1), setup=str(OUT / "setup.json"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["decision"], indent=2))
