"""Tier R-OOD candidate count (structural only: positions at t0 and record continuity, no residuals).

Chance pairs in the frozen GDP hourly copy: at t0 (every 6 h, on the hour) two GPS drifters, both drogued over
[t0, t0 + D + 3 h], within r0 <= 2 km; both have an hourly fix at every hour of that window with gap <= GAP_MAX.
Writes results/gdp_m0/{pairs_v0.jsonl, counts.json}. Each record: ids, t0, D, r0, lon/lat of the pair centre."""
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

G0 = pathlib.Path("/home/ubuntu-a/data/spb-gate0")
RAW, OUT = G0 / "raw/gdp", G0 / "results/gdp_m0"
D_H, TAIL_H, R0_KM, STEP_H, GAP_MAX_S = 12, 3, 2.0, 6, float(sys.argv[1]) if len(sys.argv) > 1 else 10800.0
RE = 6371.0


def load(n):
    return np.load(RAW / f"{n}.npy", mmap_mode="r")


def main():
    t_start = time.time()
    man = json.loads((RAW / "manifest.json").read_text())
    rs = np.asarray(load("rowsize"), np.int64)
    traj = np.repeat(np.arange(len(rs)), rs)
    gps = np.asarray(load("location_type"), bool)
    ids = np.asarray(load("id"))
    t = np.asarray(load("time"))
    if np.issubdtype(t.dtype, np.datetime64):
        t = t.astype("datetime64[s]").astype(np.int64)
    t = t.astype(np.int64)
    keep = gps[traj] & np.asarray(load("drogue_status"), bool) & (np.asarray(load("gap")) <= GAP_MAX_S) & (t % 3600 == 0)
    lat, lon = np.asarray(load("lat"))[keep], np.asarray(load("lon"))[keep]
    t, traj = t[keep], traj[keep]
    print("kept obs", keep.sum(), round(time.time() - t_start), "s", flush=True)
    # per-trajectory set of valid hours -> continuity test by sorted arrays
    order = np.lexsort((t, traj))
    t, traj, lat, lon = t[order], traj[order], lat[order], lon[order]
    start = np.searchsorted(traj, np.arange(len(rs)))
    end = np.searchsorted(traj, np.arange(len(rs)), side="right")
    K = D_H + TAIL_H

    def continuous(j, t0):
        a, b = start[j], end[j]
        i = a + np.searchsorted(t[a:b], t0)
        return i + K < b and t[i] == t0 and t[i + K] == t0 + 3600 * K

    sel = (t % (3600 * STEP_H) == 0)
    ts, tr_s, la_s, lo_s = t[sel], traj[sel], lat[sel], lon[sel]
    o = np.argsort(ts, kind="stable")
    ts, tr_s, la_s, lo_s = ts[o], tr_s[o], la_s[o], lo_s[o]
    bounds = np.flatnonzero(np.diff(ts)) + 1
    recs = []
    for g in np.split(np.arange(len(ts)), bounds):
        if len(g) < 2:
            continue
        p, q = np.deg2rad(la_s[g]), np.deg2rad(lo_s[g])
        xyz = np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], 1)
        for i, j in cKDTree(xyz).query_pairs(R0_KM / RE):
            a, b = tr_s[g[i]], tr_s[g[j]]
            if a == b:
                continue
            t0 = int(ts[g[i]])
            if not (continuous(a, t0) and continuous(b, t0)):
                continue
            r0 = float(RE * np.linalg.norm(xyz[i] - xyz[j]))
            recs.append(dict(ids=sorted([int(ids[a]), int(ids[b])]), t0_utc=t0, D=D_H, r0=r0,
                             lon=float((lo_s[g[i]] + lo_s[g[j]]) / 2), lat=float((la_s[g[i]] + la_s[g[j]]) / 2)))
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "pairs_v0.jsonl"
    with open(p, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    lon_a, lat_a = np.array([r["lon"] for r in recs]), np.array([r["lat"] for r in recs])
    yr = np.array([time.gmtime(r["t0_utc"]).tm_year for r in recs])
    boxes = {"nw_pacific_ecs (117-135E, 20-35N)": (117, 135, 20, 35), "kuroshio_ext (135-160E, 28-42N)": (135, 160, 28, 42),
             "gulf_of_mexico (98-80W, 18-31N)": (-98, -80, 18, 31), "gulf_stream (80-50W, 25-45N)": (-80, -50, 25, 45),
             "trop_pacific (180-90W, 10S-10N)": (-180, -90, -10, 10), "south_china_sea (105-121E, 0-23N)": (105, 121, 0, 23)}
    by_box = {}
    for k, (x0, x1, y0, y1) in boxes.items():
        m = (lon_a >= x0) & (lon_a <= x1) & (lat_a >= y0) & (lat_a <= y1)
        days = {(r["t0_utc"] // 86400) for r, mm in zip(recs, m) if mm}
        by_box[k] = dict(pairs=int(m.sum()), days=len(days), years={int(y): int((yr[m] == y).sum()) for y in np.unique(yr[m])})
    counts = dict(rule=dict(D_h=D_H, tail_h=TAIL_H, r0_km=R0_KM, step_h=STEP_H, gap_max_s=GAP_MAX_S, gps_only=True, drogued=True),
                  source=dict(version=man["version"], zmetadata_sha256=man["zmetadata_sha256"]),
                  pairs_file=p.name, pairs_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), n_pairs=len(recs),
                  n_days=len({r["t0_utc"] // 86400 for r in recs}), by_year={int(y): int((yr == y).sum()) for y in np.unique(yr)},
                  by_box=by_box, runtime_s=round(time.time() - t_start, 1))
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
