"""kappa_drift on LASER by cluster composition (02 sec 6.5, E4 descriptive). Reuses records.jsonl and the
pooled estimator of kappa_laser.py unchanged; L_ = drogued CARTHE, U_ = undrogued (M_/V_ ids are 'other')."""
import json, hashlib
import numpy as np

ROOT = "/home/ubuntu-a/data/spb-gate0/results/kappa_laser_v1"
B = 2000; SEED = 20261023
rng = np.random.default_rng(SEED)
recs = [json.loads(l) for l in open(f"{ROOT}/records.jsonl")]


def day_sums(rs, G):
    days = sorted({r["day"] for r in rs}); di = {x: i for i, x in enumerate(days)}
    A = np.zeros((len(days), 8))
    for r in rs:
        e = np.asarray(r["E"]["main"]); m = e.mean(0); ssw = ((e - m) ** 2).sum(0)
        A[di[r["day"]]] += [ssw[0], ssw[1], G - 1, 1, m[0], m[1], m[0] ** 2, m[1] ** 2]
    return A


def est(S8, G):
    I = 0.5 * (S8[..., 0] + S8[..., 1]) / S8[..., 2]
    n = S8[..., 3]
    vb = 0.5 * ((S8[..., 6] - S8[..., 4] ** 2 / n) + (S8[..., 7] - S8[..., 5] ** 2 / n)) / (n - 1)
    S = vb - I / G
    return S, I, S / (S + I)


def comp(ids):
    """mixed = at least one drogued and one undrogued member (reproduces the 2026-11-03 numbers in 02 sec 6.5)."""
    k = {i[0] for i in ids}
    return "drogued" if k == {"L"} else "undrogued" if k == {"U"} else "mixed" if {"L", "U"} <= k else "other"


out = {}
for D in (2, 6, 12, 24):
    for c in ("drogued", "undrogued", "mixed"):
        rs = [r for r in recs if r["G"] == 3 and r["D"] == D and 0.0 <= r["r0"] <= 2.0 and comp(r["ids"]) == c]
        nd = len({r["day"] for r in rs})
        A = day_sums(rs, 3); S, I, k = est(A.sum(0), 3)
        _, _, kb = est(rng.multinomial(nd, np.full(nd, 1.0 / nd), size=B) @ A, 3); kb = kb[np.isfinite(kb)]
        out[f"{c}-D{D}"] = dict(n_clusters=len(rs), n_days=nd, S_km2=S, I_km2=I, kappa=k,
                                ci=[float(np.quantile(kb, .025)), float(np.quantile(kb, .975))])
        print(c, D, len(rs), nd, round(S, 3), round(I, 3), round(k, 3))
out["records_sha256"] = hashlib.sha256(open(f"{ROOT}/records.jsonl", "rb").read()).hexdigest()
json.dump(out, open(f"{ROOT}/kappa_by_composition.json", "w"), indent=1, default=float)
