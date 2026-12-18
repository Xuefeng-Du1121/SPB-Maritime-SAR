"""LASER M0: structural episode counts (02 sec 6.5 execution rules, 2026-10-26). LOCKED TEST SET.

Reads only the t0 positions and whether the record is complete in [t0, t0 + delay + 3 h] (no gap, position error
<= 120 m). No position after t0 is read and no residual is computed. Near-shore exclusion: RK4 advection of the t0
positions by the 2016 forecast current; any sub-step touching a missing (land) cell excludes the cluster.
Writes results/laser_m0/{counts.json, clusters_v0.jsonl}."""
import calendar
import datetime as dt
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0")
LASER = G0 / "raw/laser/laser_spot_drifters_clean_v15.dat"
LASER_SHA = "ceebfb344534a62ecad858aaf12031b341be0eb61eb82ea591fb151a967814ba"
CUR = (G0 / "raw/forcing/multiobs_gom_2016-01-15_2016-05-05.nc", "d4daf5ab32295ed08271a32fe2037a4895be9ef6b434e974495a90ad4844bd89")
DELAYS, GS, TAIL_H, RMAX, PERR_MAX = (2, 6, 12, 24), (2, 3, 4), 3, 5.0, 120.0
OUT = ROOT / "results/laser_m0"
KM = 6371.0 * np.pi / 180.0


def load():
    if hashlib.sha256(LASER.read_bytes()).hexdigest() != LASER_SHA:
        raise ValueError("LASER hash mismatch")
    ids, rows = {}, []
    with open(LASER) as fh:
        for line in fh:
            if line.startswith("%") or not line.strip():
                continue
            p = line.split()
            t = calendar.timegm(dt.datetime.strptime(p[1] + " " + p[2][:8], "%Y-%m-%d %H:%M:%S").timetuple())
            rows.append((ids.setdefault(p[0], len(ids)), 900 * int(np.floor(t / 900 + 0.5)), float(p[3]), float(p[4]), float(p[5])))
    a = np.array(rows)
    names = np.array(sorted(ids, key=ids.get))
    k0 = int(a[:, 1].min())
    kk = ((a[:, 1] - k0) // 900).astype(int)
    NI, NK = len(names), int(kk.max()) + 1
    LAT, LON, PE = (np.full((NI, NK), np.nan) for _ in range(3))
    ii = a[:, 0].astype(int)
    LAT[ii, kk], LON[ii, kk], PE[ii, kk] = a[:, 2], a[:, 3], a[:, 4]
    return names, k0, LAT, LON, PE


def strict_land(f, t, lat, lon):
    """True where trilinear interpolation would touch a missing cell or leave the coverage (gate-0 rule)."""
    bad = (t < f.time[0]) | (t > f.time[-1]) | (lat < f.lat[0]) | (lat > f.lat[-1]) | (lon < f.lon[0]) | (lon > f.lon[-1])
    it = np.clip(np.searchsorted(f.time, t, side="right") - 1, 0, len(f.time) - 2)
    iy = np.clip(np.searchsorted(f.lat, lat, side="right") - 1, 0, len(f.lat) - 2)
    ix = np.clip(np.searchsorted(f.lon, lon, side="right") - 1, 0, len(f.lon) - 2)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                bad |= ~np.isfinite(f.u[it + a, iy + b, ix + c])
    return bad


def nearshore(f, lat, lon, t0, hours):
    """Per point: True if any RK4 sub-step of its own forecast advection touches a missing cell (vectorized)."""
    la, lo, h = np.array(lat, float), np.array(lon, float), 900.0
    bad = np.zeros(la.shape, bool)
    R = 6371000.0

    def d(la, lo, t):
        tt = np.full(la.shape, t)
        bad[:] |= strict_land(f, tt, la, lo)
        uv = f.query(tt, la, lo)
        return np.degrees(uv[:, 1] / R), np.degrees(uv[:, 0] / (R * np.cos(np.radians(la))))

    for s in range(int(hours * 4)):
        t = t0 + s * h
        a1, b1 = d(la, lo, t)
        a2, b2 = d(la + .5 * h * a1, lo + .5 * h * b1, t + .5 * h)
        a3, b3 = d(la + .5 * h * a2, lo + .5 * h * b2, t + .5 * h)
        a4, b4 = d(la + h * a3, lo + h * b3, t + h)
        la, lo = la + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), lo + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
    return bad


if __name__ == "__main__":
    from sbsar.tier_r import SurfaceField
    f = SurfaceField(CUR[0], "uo", "vo", CUR[1])
    names, k0, LAT, LON, PE = load()
    cls = np.array([n[0] in "LM" for n in names])  # True: drogued (L, M); False: undrogued (U, V)
    num = np.array([n[2:] for n in names])
    NK = LAT.shape[1]
    t_of = lambda k: k0 + 900 * k  # noqa: E731
    K0 = [k for k in range(NK) if t_of(k) % 21600 == 0]
    OUT.mkdir(parents=True, exist_ok=True)
    counts, excl, clusters = {}, {}, []
    for D in DELAYS:
        W = (D + TAIL_H) * 4
        used = {G: {} for G in GS}
        for k in K0:
            if k + W >= NK:
                continue
            ok = np.isfinite(LAT[:, k:k + W + 1]).all(1) & (PE[:, k:k + W + 1] <= PERR_MAX).all(1)
            vi = np.where(ok)[0]
            if len(vi) < 2:
                continue
            day = dt.datetime.utcfromtimestamp(t_of(k)).date().isoformat()
            la0, lo0 = LAT[vi, k], LON[vi, k]
            shore = nearshore(f, la0, lo0, t_of(k), D)  # forecast from the t0 positions only
            cl = la0.mean()
            y, x = la0 * KM, lo0 * KM * np.cos(np.radians(cl))
            dm = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
            for G in GS:
                ud = used[G].setdefault(day, set())
                cand = [j for j in range(len(vi)) if num[vi[j]] not in ud]
                if len(cand) < G:
                    continue
                c = np.array(cand)
                sub = dm[np.ix_(c, c)]
                tl = []
                for tp in {tuple(sorted(r)) for r in np.argsort(sub, axis=1)[:, :G]}:
                    a_ = np.array(tp)
                    if len({num[vi[c[q]]] for q in tp}) < G:
                        continue
                    md = sub[np.ix_(a_, a_)].max()
                    if md <= RMAX:
                        tl.append((md, tp))
                tl.sort()
                taken = set()
                for md, tp in tl:
                    if not taken.isdisjoint(tp):
                        continue
                    taken.update(tp)
                    m = vi[c[list(tp)]]
                    ud.update(num[m].tolist())
                    if shore[c[list(tp)]].any():
                        excl[(G, D)] = excl.get((G, D), 0) + 1
                        continue
                    comp = "drogued" if cls[m].all() else ("undrogued" if not cls[m].any() else "mixed")
                    rb = "r<=0.5" if md <= 0.5 else ("0.5<r<=2" if md <= 2 else "2<r<=5")
                    clusters.append(dict(G=G, D=D, day=day, t0_utc=int(t_of(k)), r0=float(md), rbin=rb, comp=comp,
                                         ids=names[m].tolist()))
                    key = f"G{G}_D{D}_{rb}_{comp}"
                    counts.setdefault(key, {"clusters": 0, "days": set()})
                    counts[key]["clusters"] += 1
                    counts[key]["days"].add(day)
        print("delay", D, "clusters so far", len(clusters), flush=True)
    with open(OUT / "clusters_v0.jsonl", "w") as fh:
        for c in clusters:
            fh.write(json.dumps(c) + "\n")
    summ = {k: dict(clusters=v["clusters"], days=len(v["days"])) for k, v in sorted(counts.items())}
    for G in GS:
        for D in DELAYS:
            sel = [c for c in clusters if c["G"] == G and c["D"] == D and c["r0"] <= 2.0]
            summ[f"G{G}_D{D}_r<=2_all"] = dict(clusters=len(sel), days=len({c["day"] for c in sel}),
                                              by_comp={k: sum(c["comp"] == k for c in sel) for k in ("drogued", "undrogued", "mixed")})
    out = dict(counts=summ, excluded_nearshore={f"G{a}_D{b}": v for (a, b), v in excl.items()},
               laser_sha256=LASER_SHA, forcing_sha256=CUR[1],
               clusters_sha256=hashlib.sha256((OUT / "clusters_v0.jsonl").read_bytes()).hexdigest(),
               note="structural only: t0 positions and record completeness; no later positions read")
    (OUT / "counts.json").write_text(json.dumps(out, indent=2))
    for G in GS:
        print({D: out["counts"][f"G{G}_D{D}_r<=2_all"] for D in DELAYS})
