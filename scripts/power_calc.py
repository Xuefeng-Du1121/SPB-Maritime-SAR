"""Power calculation and B1 selection (02 sec 6.5 execution rules, 2026-10-26).
Inputs: results/pilot/episodes.jsonl, results/dev/runs.jsonl, results/laser_m0/counts.json.
Writes results/power/power.json."""
import json
import pathlib

import numpy as np
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/power"
Z80 = norm.ppf(0.8)
SEED = 20261027


def pairs(rows, a, b, key="success_rate"):
    by = {}
    for r in rows:
        by.setdefault((r["index"], r["day"]), {})[r["belief"]] = r[key]
    return [(day, v[a] - v[b]) for (i, day), v in by.items() if a in v and b in v]


def icc(d):
    """One-way ANOVA ICC of paired differences grouped by day (balanced or not)."""
    groups = {}
    for day, x in d:
        groups.setdefault(day, []).append(x)
    g = [np.array(v) for v in groups.values() if len(v) >= 2]
    k, n = len(g), sum(len(v) for v in g)
    if k < 2:
        return float("nan")
    grand = np.concatenate(g).mean()
    msb = sum(len(v) * (v.mean() - grand) ** 2 for v in g) / (k - 1)
    msw = sum(((v - v.mean()) ** 2).sum() for v in g) / (n - k)
    m0 = (n - sum(len(v) ** 2 for v in g) / n) / (k - 1)
    return float((msb - msw) / (msb + (m0 - 1) * msw))


def icc_ci(d, B=2000):
    groups = {}
    for day, x in d:
        groups.setdefault(day, []).append(x)
    days = list(groups)
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(B):
        pick = rng.choice(len(days), len(days))
        vals.append(icc([(j, x) for j, i in enumerate(pick) for x in groups[days[i]]]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def mde(sd, n, m_bar, rho, alpha):
    deff = 1 + max(m_bar - 1, 0) * max(rho, 0)
    return float((norm.ppf(1 - alpha / 2) + Z80) * sd * np.sqrt(deff / n))


if __name__ == "__main__":
    pilot = [json.loads(l) for l in open(ROOT / "results/pilot/episodes.jsonl")]
    dev = [json.loads(l) for f in ("runs.jsonl", "runs_b1ext.jsonl", "runs_h3.jsonl") if (ROOT / "results/dev" / f).exists()
           for l in open(ROOT / "results/dev" / f)]
    laser = json.loads((ROOT / "results/laser_m0/counts.json").read_text())["counts"]
    out = {}

    # B1: D with the highest pooled success on the pilot episodes (ties: lower TTD)
    b1 = [r for r in dev if r["set"] == "b1"]
    grid = sorted({r["belief"] for r in b1}, key=lambda s: float(s.split("D")[1]))
    tab = {g: dict(success_rate=float(np.mean([r["success_rate"] for r in b1 if r["belief"] == g])),
                   ttd_all=float(np.mean([r["ttd_all"] for r in b1 if r["belief"] == g]))) for g in grid}
    best = max(grid, key=lambda g: (tab[g]["success_rate"], -tab[g]["ttd_all"]))
    edge = best in (grid[0], grid[-1])
    rows = pilot + [dict(r, belief="B1") for r in b1 if r["belief"] == best]
    d41 = pairs(rows, "B4", "B1")
    sd41 = float(np.std([x for _, x in d41], ddof=1))
    out["B1"] = dict(grid=tab, selected=best, at_grid_edge=edge,
                     B4_minus_B1_success=float(np.mean([x for _, x in d41])), sd_B4_minus_B1=sd41,
                     mde_vs_B1={f"n{n}": {f"alpha{a}": mde(sd41, n, n / 77, 0.0, a) for a in (0.05, 0.01)}
                                for n in (400, 800, 1600)},
                     note="extend the grid by one step (x3) and re-evaluate" if edge else "frozen")

    # H1 (LASER test, B4 - B0, delay 12 h, G = 3): sd from pilot 12-h episodes + icc set, ICC from icc set
    p12 = [r for r in pilot if r["delay_h"] == 12]
    d_pilot = pairs(p12, "B4", "B0")
    d_icc = pairs([r for r in dev if r["set"] == "icc"], "B4", "B0")
    sd = float(np.std([x for _, x in d_pilot + d_icc], ddof=1))
    rho, rho_ci = icc(d_icc), icc_ci(d_icc)
    h1 = {}
    for comp in ("all", "drogued", "undrogued", "mixed"):
        key = "G3_D12_r<=2_all"
        c = laser[key]
        n = c["clusters"] if comp == "all" else c["by_comp"][comp]
        if n == 0:
            continue
        days = c["days"]
        for target in sorted({n, min(n, 800), min(n, 400), min(n, 200)}, reverse=True):
            m_bar = target / days  # subsample spread over all days (first run used n / days for every row: conservative)
            h1[f"{comp}_n{target}"] = {f"alpha{a}": {f"rho{r:.2f}": mde(sd, target, m_bar, r, a)
                                                      for r in (0.0, rho, rho_ci[1])} for a in (0.05, 0.01)}
    out["H1"] = dict(sd_paired_success=sd, icc=rho, icc_ci=rho_ci, n_icc_days=len({d for d, _ in d_icc}),
                     pilot_effect_12h=float(np.mean([x for _, x in d_pilot])),
                     laser_G3_D12=laser["G3_D12_r<=2_all"], mde=h1)

    # H2 (Tier S, B4 - B2, G = 3): sd and ICC by scenario
    d_ts = pairs([r for r in dev if r["set"] == "ts"], "B4", "B2")
    sd2, rho2 = float(np.std([x for _, x in d_ts], ddof=1)), icc(d_ts)
    m2 = len(d_ts) / len({d for d, _ in d_ts})
    out["H2"] = dict(effect=float(np.mean([x for _, x in d_ts])), sd=sd2, icc=rho2, n=len(d_ts),
                     mde={f"n{n}": {f"alpha{a}": mde(sd2, n, n / 14, rho2, a) for a in (0.05, 0.01)} for n in (200, 400, 800)})

    # H5 (LASER mixed clusters, B4 - B0 non-inferiority): achievable margin at 80% power, one-sided
    c = laser["G3_D12_r<=2_all"]
    nm = c["by_comp"]["mixed"]
    if nm:
        ach = {a: mde(sd, nm, nm / max(c["days"], 1), rho_ci[1], 2 * a) for a in (0.025, 0.005)}
        margin = max(0.03, np.ceil(ach[0.025] * 200) / 200)
        out["H5"] = dict(n_mixed=nm, achievable_margin=ach, margin=float(margin),
                         status="confirmatory" if ach[0.025] <= 0.05 else "descriptive (underpowered)")
    else:
        out["H5"] = dict(n_mixed=0, status="descriptive (no mixed clusters)")
    h3 = {d: pairs([r for r in dev if r["set"] == f"h3-d{d}"], "B4", "B0") for d in (2, 24)}
    if all(h3.values()):
        a, b = np.array([x for _, x in h3[24]]), np.array([x for _, x in h3[2]])
        sd3 = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) * np.sqrt(len(a)))  # per-cell sd of the DiD
        out["H3"] = dict(gain_24h=float(a.mean()), gain_2h=float(b.mean()), did=float(a.mean() - b.mean()),
                         sd_cell=sd3, n_per_cell=len(a),
                         mde={f"n{n}": {f"alpha{al}": float((norm.ppf(1 - al / 2) + Z80) * sd3 / np.sqrt(n)) for al in (0.05, 0.01)}
                              for n in (200, 400, 800)})
    out["H4"] = "regression slope; power assessed after E4 (no pilot analogue)"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
