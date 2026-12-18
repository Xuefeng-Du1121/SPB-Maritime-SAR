"""Positive-detection update (01 sec 2.2 step 3). Use exactly one of scheme A (default) or B; "AB" stacks them and
exists only so that the tests can show it counts y twice."""
from __future__ import annotations

import numpy as np

from .nested import systematic


def _cloud_moments(b, g):
    h = np.einsum("mn,mni->mi", b.w[:, g], b.X[:, g])
    d = b.X[:, g] - h[:, None]
    return h, np.einsum("mn,mni,mnj->mij", b.w[:, g], d, d)


def _wcov(W, a, c):
    return ((a - W @ a) * W[:, None]).T @ (c - W @ c)


def _remaining(b, g):
    return [r for r in range(b.shape[1]) if r != g and not b.found[r]]


def _shared_state(b, rem, with_z):
    parts = [np.einsum("mn,mni->mi", b.w[:, r], b.X[:, r]) for r in rem]
    if with_z and b.Z is not None:
        parts.append(b.Z)
    return np.concatenate(parts, axis=1) if parts else np.zeros((b.shape[0], 0))


def _apply_state(b, rem, z_old, z_new, with_z):
    dz = z_new - z_old
    delta = dz[:, : 2 * len(rem)].reshape(len(dz), len(rem), 2)
    if rem:
        b.translate(rem, delta)
    if with_z and b.Z is not None:
        b.Z = z_new[:, 2 * len(rem):]
    return delta


def _enkf(b, g, y, R, rng, update_z=True):
    """Scheme A: perturbed-observation EnKF over the outer ensemble; outer weights are not changed by y.
    The state of member m is the cloud mean of every remaining target (plus Z if update_z); the update of a cloud
    mean is the translation of that cloud. A translation variable initialised at zero for every member would have
    zero ensemble covariance and therefore zero gain."""
    rem = _remaining(b, g)
    h, P = _cloud_moments(b, g)
    Sy = np.einsum("m,mij->ij", b.W, P) + R * np.eye(2)
    z = _shared_state(b, rem, update_z)
    K = _wcov(b.W, z, h) @ np.linalg.inv(_wcov(b.W, h, h) + Sy)
    e = rng.multivariate_normal(np.zeros(2), Sy, size=len(h))
    delta = _apply_state(b, rem, z, z + (y + e - h) @ K.T, update_z)
    return dict(rem=rem, h=h, Sy=Sy, delta=delta)


def _reweight(b, g, y, R, detect_prob=None):
    """Scheme B weight step: smoothed likelihood N(y; h_m, P_m + R I), times p_d of the member if given."""
    h, P = _cloud_moments(b, g)
    S = P + R * np.eye(2)
    r = y - h
    lw = np.log(b.W) - 0.5 * np.einsum("mi,mij,mj->m", r, np.linalg.inv(S), r) - 0.5 * np.log(np.linalg.det(S))
    if detect_prob is not None:
        lw = lw + np.log(np.maximum(detect_prob, 1e-300))
    W = np.exp(lw - lw.max())
    b.W = W / W.sum()


def _regularise(b, g, rng, a):
    """Scheme B jitter: resample the outer ensemble, then Liu-West shrinkage plus kernel noise matched to the weighted
    posterior covariance of the shared state, applied as a common translation of the remaining clouds of a member."""
    rem = _remaining(b, g)
    z = _shared_state(b, rem, True)
    zb, C = b.W @ z, _wcov(b.W, z, z)
    b.reindex_outer(systematic(b.W, len(b.W), rng))
    z = _shared_state(b, rem, True)
    vals, vecs = np.linalg.eigh(C)
    Lc = vecs * np.sqrt(np.clip(vals, 0.0, None))
    _apply_state(b, rem, z, a * z + (1 - a) * zb + np.sqrt(1 - a * a) * rng.standard_normal(z.shape) @ Lc.T, True)
    return rem


def update_positive(b, g, y, R, rng, scheme="A", recompute=True, detect_prob=None, a=0.98, update_z=True):
    """Target g confirmed at y, position noise variance R per axis. Scheme A returns the EnKF quantities
    (remaining targets, predicted observation h, innovation covariance Sy, applied translations)."""
    y = np.asarray(y, float)
    info = None
    if scheme == "A":
        info = _enkf(b, g, y, R, rng, update_z)
        rem = info["rem"]
    elif scheme == "B":
        _reweight(b, g, y, R, detect_prob)
        rem = _regularise(b, g, rng, a)
    elif scheme == "AB":
        _reweight(b, g, y, R, detect_prob)
        rem = _enkf(b, g, y, R, rng)["rem"]
    else:
        raise ValueError(scheme)
    if recompute:
        b.recompute_negative(rem)
    b.found[g] = True
    b.mu[g] = 0.0
    return info
