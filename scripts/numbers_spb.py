"""Every number cited in the SPB manuscript, as LaTeX macros generated from the result files.

\\res{exp}{cell}{field}; cell is the JSON path joined by ':' with the container keys (cells, contrasts, means,
secondary, points, prediction) dropped. Contrast dicts (mean + ci) give d (signed), dpp (signed, percentage
points), ci, lo, hi, p, n, nd; rate dicts (success_rate) give s, spct, ttd, all, n. Other scalars keep their key.
Usage: python scripts/numbers_spb.py  ->  results/numbers/numbers_spb.tex (+ keys.txt, the list of macros)
"""
import csv, hashlib, json, math, sys
from pathlib import Path

SAR = Path("/home/ubuntu-a/data/spb-sar")
G0 = Path("/home/ubuntu-a/data/spb-gate0/results")
OUT = SAR / "results/numbers"
SOURCES = {
    "e1": SAR / "results/e1/summary.json",
    "e2e3": SAR / "results/e2e3/summary.json",
    "e4": SAR / "results/e4/summary.json",
    "e4r": SAR / "results/e4/tier_r.json",
    "e568": SAR / "results/e568/summary.json",
    "e7": SAR / "results/e7/summary.json",
    "e3r": SAR / "results/e3r/summary.json",
    "eood": SAR / "results/eood/summary.json",
    "power": SAR / "results/power/power.json",
    "pilot": SAR / "results/pilot/summary.json",
    "sbc": SAR / "results/m3/v3/sbc_summary.json",  # registered SBC, accepted config (M64 N32 n_mh10)
    "sbce": SAR / "results/m3/v3-early/sbc_summary.json",  # same config, 40-step arm
    "sbc2": SAR / "results/m3/v2/sbc_summary.json",  # before the n_mh / M change
    "gate0": G0 / "gate0_v1/summary.json",
    "klaser": G0 / "kappa_laser_v1/summary.json",
    "kcomp": G0 / "kappa_laser_v1/kappa_by_composition.json",
}
TABLES = {"kglad": G0 / "gate0_v1/kappa_table.csv", "kltab": G0 / "kappa_laser_v1/kappa_table.csv"}
DROP = {"cells", "contrasts", "means", "secondary", "points", "prediction"}
SKIP = {"rows", "first", "setup", "cost_note", "inputs", "script_sha256", "numpy", "pandas", "note", "status",
        "selected", "primary_cell", "pooled_basins", "records_sha256"}
MINUS = r"\ensuremath{-}"
defs = {}


def num(x, dp=3, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return r"\textbf{n/a}"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int) and not sign:
        return f"{x:,}".replace(",", r"\,")
    s = f"{abs(x):,.{dp}f}".replace(",", r"\,")
    if float(s.replace(r"\,", "")) == 0.0:
        return s
    return (MINUS if x < 0 else "+" if sign else "") + s


def auto(x):
    if isinstance(x, (bool, int)):
        return num(x)
    a = abs(x)
    return num(x, 0 if a >= 1000 else 1 if a >= 10 else 3)


def pval(p):
    return r"\ensuremath{<}0.001" if p < 0.001 else num(p, 3)


def prel(p):  # p with its relation sign, for running text: $p$\res{..}{pr} -> p<0.001 or p=0.012
    return r"\ensuremath{<}0.001" if p < 0.001 else r"\ensuremath{=}" + num(p, 3)


def put(exp, cell, field, val):
    key = (exp, cell, field)
    if key in defs and defs[key] != val:
        sys.exit(f"macro collision {key}: {defs[key]} vs {val}")
    defs[key] = val


def ci(c, dp=3):
    return f"[{num(c[0], dp)}, {num(c[1], dp)}]"


def contrast(exp, cell, d):
    put(exp, cell, "d", num(d["mean"], 3, True))
    put(exp, cell, "dpp", num(100 * d["mean"], 1, True))
    put(exp, cell, "ci", ci(d["ci"]))
    put(exp, cell, "cipp", ci([100 * v for v in d["ci"]], 1))
    put(exp, cell, "lo", num(d["ci"][0]))
    put(exp, cell, "hi", num(d["ci"][1]))
    if "p_one_sided" in d:
        put(exp, cell, "p", pval(d["p_one_sided"]))
        put(exp, cell, "pr", prel(d["p_one_sided"]))
    for k in ("n", "n_episodes"):
        if k in d:
            put(exp, cell, "n", num(d[k]))
    for k in ("n_days", "n_scenarios", "n_groups", "n_clusters"):
        if k in d:
            put(exp, cell, "nd", num(d[k]))
    for k, v in d.items():  # extra scalars carried by a few contrasts (H3 gains, bonferroni flags)
        if k not in ("mean", "ci", "p_one_sided", "n", "n_episodes", "n_days", "n_scenarios", "n_groups", "n_clusters"):
            walk(exp, [cell, k] if cell else [k], v)


def rate(exp, cell, d):
    put(exp, cell, "s", num(d["success_rate"]))
    put(exp, cell, "spct", num(100 * d["success_rate"], 1))
    if "ttd_all" in d:
        put(exp, cell, "ttd", num(d["ttd_all"]))
    if "all_found" in d:
        put(exp, cell, "all", num(d["all_found"]))
    if "outside" in d:
        put(exp, cell, "outside", num(d["outside"]))
    if "n" in d:
        put(exp, cell, "n", num(d["n"]))


def name(path):
    parts = [str(p).replace("|", ":").replace(" / ", ":").replace(" ", "-") for p in path if p not in DROP]
    return ":".join(parts)


def walk(exp, path, o):
    if path and path[-1] in SKIP:
        return
    if isinstance(o, dict):
        if "mean" in o and "ci" in o:
            return contrast(exp, name(path), o)
        if "success_rate" in o:
            return rate(exp, name(path), o)
        for k, v in o.items():
            walk(exp, path + [k], v)
    elif isinstance(o, list):
        if len(o) == 2 and all(isinstance(v, (int, float)) for v in o):
            f = name(path[-1:])
            put(exp, name(path[:-1]), f, ci(o))
            put(exp, name(path[:-1]), f + "lo", num(o[0]))
            put(exp, name(path[:-1]), f + "hi", num(o[1]))
    elif isinstance(o, (int, float)):
        f = name(path[-1:])
        put(exp, name(path[:-1]), f, pval(o) if f.startswith("p_") else auto(o))
        if f.startswith("p_"):
            put(exp, name(path[:-1]), f + "r", prel(o))


hashes = {}
for exp, p in SOURCES.items():
    hashes[exp] = hashlib.sha256(p.read_bytes()).hexdigest()
    walk(exp, [], json.loads(p.read_text()))
for exp, p in TABLES.items():
    hashes[exp] = hashlib.sha256(p.read_bytes()).hexdigest()
    for r in csv.DictReader(p.open()):
        cell = f"{r['variant']}:G{r['G']}:D{r['D']}:{r['rbin']}"
        for k in ("n_clusters", "n_days", "S_km2", "I_km2", "kappa", "rms_km"):
            if r.get(k):
                put(exp, cell, k, auto(int(r[k]) if k.startswith("n_") else float(r[k])))
        if r.get("ci_lo"):
            put(exp, cell, "ci", ci([float(r["ci_lo"]), float(r["ci_hi"])]))

# short names used in the running text
g0, kl, kc = (json.loads(SOURCES[k].read_text()) for k in ("gate0", "klaser", "kcomp"))
for cell, row in (("glad", g0["gate_row"]), ("laser", kl["gate_row"])):
    put("kappa", cell, "main", num(row["kappa"]))
    put("kappa", cell, "mainci", ci([row["ci_lo"], row["ci_hi"]]))
    put("kappa", cell, "S", num(row["S_km2"], 1))
    put("kappa", cell, "I", num(row["I_km2"], 2))
    put("kappa", cell, "n", num(int(row["n_clusters"])))
    put("kappa", cell, "nd", num(int(row["n_days"])))
for c in ("drogued", "undrogued", "mixed"):
    d = kc[f"{c}-D12"]
    put("kappa", "laser", c, num(d["kappa"]))
    put("kappa", "laser", c + "ci", ci(d["ci"]))
    put("kappa", "laser", c + "I", num(d["I_km2"], 2))
put("power", "icc", "value", num(json.loads(SOURCES["power"].read_text())["H1"]["icc"], 2))

# OE revision: E-REV (M5 GLORYS12 product error, M6 PVF-greedy peak switching)
erev = SAR / "results/erev/summary.json"
if erev.exists():
    hashes["erev"] = hashlib.sha256(erev.read_bytes()).hexdigest()
    ej = json.loads(erev.read_text())
    if "m6" in ej:  # a contrast named success_rate would be read as a rate dict
        ej["m6"]["contrasts"]["succ"] = ej["m6"]["contrasts"].pop("success_rate")
        ej["m6"]["diag"] = {b: {("succ" if k == "success_rate" else k): v for k, v in d.items()} for b, d in ej["m6"].pop("means").items()}
    walk("erev", [], ej)
    if "m6" in ej:  # one-decimal forms for the running text
        tdg = ej["m6"]["contrasts"]["turn_deg"]
        put("erev", "m6:turn_deg", "d1", num(tdg["mean"], 1, True)); put("erev", "m6:turn_deg", "ci1", ci(tdg["ci"], 1))
        for b_, d_ in ej["m6"]["diag"].items():
            put("erev", f"m6:diag:{b_}", "switch_rate1", num(d_["switch_rate"], 1))

# OE revision: LASER B4 - B2 on the descriptive subset (paired, launch-day bootstrap as E1)
import numpy as np  # noqa: E402
runs1 = SAR / "results/e1/runs.jsonl"
hashes["e1runs"] = hashlib.sha256(runs1.read_bytes()).hexdigest()
by = {}
for line in runs1.open():
    r = json.loads(line)
    if r["planner"] == "anchor":
        by.setdefault((r["index"], r["day"]), {})[r["belief"]] = r["success_rate"]
pairs = [(day, v["B4"] - v["B2"]) for (i, day), v in by.items() if "B2" in v and "B4" in v]
days = sorted({d for d, _ in pairs})
s = np.array([sum(x for d, x in pairs if d == day) for day in days]); n = np.array([sum(1 for d, _ in pairs if d == day) for day in days])
w = np.random.default_rng(20261028).multinomial(len(days), np.full(len(days), 1 / len(days)), size=2000)
boot = (w @ s) / (w @ n)
contrast("e1", "B4_B2_succ", dict(mean=float(s.sum() / n.sum()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                  p_one_sided=float((np.sum(boot <= 0) + 1) / 2001), n_episodes=int(n.sum()), n_days=len(days)))

# OE revision: practical bound of Proposition 2 on LASER at 12 h (per axis; detection error 50 m)
row = kl["gate_row"]
sd_km = math.sqrt(row["S_km2"] + row["I_km2"] + 0.05 ** 2)
disp_km = 8.0 * 43200.0 / 1000.0          # separation per unit leeway difference: 8 m/s steady wind for 12 h
put("bound", "laser", "sd_km", num(sd_km, 1))
put("bound", "laser", "disp_km", num(disp_km, 0))
put("bound", "laser", "dlam", num(sd_km / disp_km, 3))

# E6 harmful rates (registered t = 0 criterion) are only in the per-episode records
runs568 = SAR / "results/e568/runs.jsonl"
hashes["e568runs"] = hashlib.sha256(runs568.read_bytes()).hexdigest()
e6 = {}
for line in runs568.open():
    r = json.loads(line)
    if str(r.get("cell", "")).startswith("e6") and "harmful" in r:
        e6.setdefault(r["cell"], []).append(r)
for cell, rs in e6.items():
    put("e6h", cell, "harmful", num(sum(bool(r["harmful"]) for r in rs) / len(rs)))
    put("e6h", cell, "harmfuldist", num(sum(bool(r["harmful_dist"]) for r in rs) / len(rs)))
    q = sorted(float(r["value_ratio"]) for r in rs)
    put("e6h", cell, "qmed", num(q[len(q) // 2]))
    put("e6h", cell, "n", num(len(rs)))

OUT.mkdir(parents=True, exist_ok=True)
lines = ["% generated by scripts/numbers_spb.py -- do not edit by hand"]
lines += [f"% {k} sha256 {h}" for k, h in hashes.items()]
lines.append(r"\providecommand{\res}[3]{\ifcsname r@#1@#2@#3\endcsname\csname r@#1@#2@#3\endcsname\else\textbf{??}\fi}")
for (e, c, f), v in sorted(defs.items()):
    lines.append(rf"\expandafter\def\csname r@{e}@{c}@{f}\endcsname{{{v}}}")
(OUT / "numbers_spb.tex").write_text("\n".join(lines) + "\n")
(OUT / "keys.txt").write_text("\n".join(f"{e}\t{c}\t{f}\t{v}" for (e, c, f), v in sorted(defs.items())) + "\n")
print(len(defs), "macros ->", OUT / "numbers_spb.tex")
