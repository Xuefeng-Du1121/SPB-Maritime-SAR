"""Forcing used by the truth and by the beliefs (01 sec 6.3)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from peva_sim.ocean_field import OceanField

WIND_ECS_2018 = Path("/home/ubuntu-a/data/spb-gate0/raw/forcing/wind_l4_ecs_2018-01-01_2018-02-01.nc")
WIND_ECS_2018_SHA256 = "9fe743e0881dd1a3c1e0f88c9f4f17dc6f022fd7be76442092668909044c1e52"


def load_wind(path=WIND_ECS_2018, sha256=WIND_ECS_2018_SHA256):
    """CMEMS WIND_GLO_PHY_L4_MY_012_006 (0.125 deg hourly stress-equivalent 10-m wind), frozen subset."""
    if sha256 and hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha256:
        raise ValueError("wind forcing hash mismatch")
    return OceanField(path, u="eastward_wind", v="northward_wind")


class FieldSampler:
    """Trilinear interpolation of an OceanField, as OceanField.query, but without raising mid-episode: corners on
    missing (land) cells get zero weight and the others are renormalised, a point whose corners are all missing
    gets zero velocity, and queries outside the coverage are clamped to the edge. Both events are counted."""

    def __init__(self, field):
        self.f = field
        self.n_clamped = 0
        self.n_land = 0

    def query(self, t, lat, lon):
        f = self.f
        t, lat, lon = np.broadcast_arrays(np.asarray(t, float), np.asarray(lat, float), np.asarray(lon, float))
        idx, frac = [], []
        for axis, q in ((f.time, t), (f.lat, lat), (f.lon, lon)):
            qc = np.clip(q, axis[0], axis[-1])
            self.n_clamped += int(np.count_nonzero(qc != q))
            i = np.clip(np.searchsorted(axis, qc, side="right") - 1, 0, len(axis) - 2)
            idx.append(i)
            frac.append((qc - axis[i]) / (axis[i + 1] - axis[i]))
        (it, iy, ix), (ft, fy, fx) = idx, frac
        out = np.zeros(t.shape + (2,))
        wsum = np.zeros(t.shape)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = (ft if a else 1 - ft) * (fy if b else 1 - fy) * (fx if c else 1 - fx)
                    u, v = f.u[it + a, iy + b, ix + c], f.v[it + a, iy + b, ix + c]
                    ok = np.isfinite(u) & np.isfinite(v)
                    w = np.where(ok, w, 0.0)
                    out[..., 0] += w * np.where(ok, u, 0.0)
                    out[..., 1] += w * np.where(ok, v, 0.0)
                    wsum += w
        land = wsum <= 1e-12
        self.n_land += int(np.count_nonzero(land))
        out /= np.where(land, 1.0, wsum)[..., None]
        out[land] = 0.0
        return out
