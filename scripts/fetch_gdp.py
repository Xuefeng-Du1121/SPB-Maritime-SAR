"""Frozen local copy of the GDP hourly collection v2.01.1 (NOAA open data, zarr), only the variables Tier R-OOD needs.
Mirrors the raw zarr chunk files (resumable, per-request timeout) into raw/gdp/zarr/, then writes raw/gdp/<var>.npy
and raw/gdp/manifest.json (source, version, .zmetadata sha256, per-file sha256)."""
import datetime as dt
import hashlib
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import zarr

URL = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr"
OUT = pathlib.Path("/home/ubuntu-a/data/spb-gate0/raw/gdp")
Z = OUT / "zarr"
TRAJ = ["id", "rowsize", "location_type", "typebuoy", "drogue_lost_date", "deploy_date", "end_date", "DrogueType"]
OBS = ["time", "lat", "lon", "drogue_status", "gap", "err_lat", "err_lon"]
S = requests.Session()


def fetch(key):
    p = Z / key
    if p.exists():
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    for k in range(10):
        try:
            r = S.get(f"{URL}/{key}", timeout=(15, 120))
            if r.status_code == 404:
                return 0  # missing chunk = fill value
            r.raise_for_status()
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(p)
            return len(r.content)
        except Exception as e:  # noqa: BLE001
            print("retry", key, k, type(e).__name__, flush=True)
            time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"failed {key}")


t0 = time.time()
meta = S.get(f"{URL}/.zmetadata", timeout=(15, 120)).content
Z.mkdir(parents=True, exist_ok=True)
(Z / ".zmetadata").write_bytes(meta)
md = json.loads(meta)["metadata"]
for k, v in md.items():  # small metadata files so the local store opens like the remote one
    (Z / k).parent.mkdir(parents=True, exist_ok=True)
    (Z / k).write_text(json.dumps(v))
keys = []
for v in TRAJ + OBS:
    za = md[f"{v}/.zarray"]
    n = -(-za["shape"][0] // za["chunks"][0])
    sep = za.get("dimension_separator", ".")
    keys += [f"{v}/{i}" + (sep + "0") * (len(za["shape"]) - 1) for i in range(n)]
print("chunks", len(keys), flush=True)
got = 0
with ThreadPoolExecutor(8) as ex:
    for i, b in enumerate(ex.map(fetch, keys)):
        got += b
        if i % 100 == 0:
            print("chunk", i, "of", len(keys), round(got / 1e6), "MB", round(time.time() - t0), "s", flush=True)
root = zarr.open_consolidated(str(Z), mode="r")
man = dict(source_url=URL, doi="10.25921/x46c-3620", version="v2.01.1", zmetadata_sha256=hashlib.sha256(meta).hexdigest(),
           attrs={k: str(v) for k, v in root.attrs.items()}, files={},
           created_utc=dt.datetime.utcnow().isoformat(timespec="seconds") + "Z")
for v in TRAJ + OBS:
    a = root[v][:]
    p = OUT / f"{v}.npy"
    np.save(p, a)
    man["files"][v] = dict(shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                           zarr_attrs={k: str(x) for k, x in root[v].attrs.items()})
    print(v, a.shape, a.dtype, round(time.time() - t0), "s", flush=True)
(OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
print("DONE", round(time.time() - t0), "s", flush=True)
