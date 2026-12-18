"""Nested particle belief for co-drifting targets (01 sec 2.1-2.2).

Outer member m carries the shared state psi^(m) (optional extra parameters Z, e.g. b, lambda); inner cloud (m, g)
carries target g given psi^(m).
  W      (M,)        outer weights, normalised
  X      (M,G,N,2)   inner positions
  w      (M,G,N)     inner weights, normalised per (m, g)
  logL   (M,G,N)     cumulative log miss probability of each inner particle along its stored path
  S      (M,G,N,k)   optional static inner variables (e.g. individual leeway offset nu)
  paths  list of (M,G,N,2): positions at every coverage step (ancestry kept on resampling)
  mu     (G,)        undetected mass per target (intensity mode, 01 sec 2.4)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def segment_distance(p, a, b):
    """Distance from points p (..., 2) to segments a_i -> b_i (S, 2); returns (..., S)."""
    ab = b - a
    ap = p[..., None, :] - a
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    d = ap - t[..., None] * ab
    return np.sqrt((d * d).sum(-1))


class SegmentSweep:
    """Coverage of one control step: UAV i flew a_i -> b_i; q(d) = p_d max(0, 1 - (d / r_s)^2)."""

    def __init__(self, a, b, p_d, r_s):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.p_d, self.r_s = float(p_d), float(r_s)

    def log_miss(self, x):
        d = segment_distance(x, self.a, self.b)
        q = self.p_d * np.clip(1.0 - (d / self.r_s) ** 2, 0.0, None)
        return np.log1p(-q).sum(-1)


def systematic(weights, n, rng):
    c = np.cumsum(weights)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n)


@dataclass
class NestedBelief:
    W: np.ndarray
    X: np.ndarray
    w: np.ndarray
    logL: np.ndarray
    mu: np.ndarray
    found: np.ndarray
    Z: np.ndarray | None = None
    S: np.ndarray | None = None
    store_paths: bool = True
    paths: list = field(default_factory=list)
    coverage: list = field(default_factory=list)

    @classmethod
    def from_samples(cls, X, Z=None, S=None, store_paths=True):
        M, G, N, _ = X.shape
        return cls(W=np.full(M, 1.0 / M), X=np.array(X, float), w=np.full((M, G, N), 1.0 / N),
                   logL=np.zeros((M, G, N)), mu=np.ones(G), found=np.zeros(G, bool),
                   Z=None if Z is None else np.array(Z, float), S=None if S is None else np.array(S, float),
                   store_paths=store_paths)

    @property
    def shape(self):
        return self.X.shape[:3]

    def particles(self, g):
        """Flattened weighted particles of target g; weights sum to 1, mu[g] returned separately."""
        wt = (self.W[:, None] * self.w[:, g]).ravel()
        return self.X[:, g].reshape(-1, 2), wt / wt.sum(), self.mu[g]

    def outer_ess(self):
        return 1.0 / np.sum(self.W ** 2)

    def update_negative(self, sweep, skip=()):
        """Every step, every undetected target not confirmed in this step (01 sec 2.2 step 2)."""
        lm = sweep.log_miss(self.X)
        for g in range(self.shape[1]):
            if self.found[g] or g in skip:
                continue
            l = np.exp(lm[:, g])
            L = (self.w[:, g] * l).sum(-1)
            self.mu[g] *= float(self.W @ L)
            self.W = self.W * L
            self.W /= self.W.sum()
            self.w[:, g] = self.w[:, g] * l / L[:, None]
            self.logL[:, g] += lm[:, g]
        if self.store_paths:
            self.paths.append(self.X.copy())
            self.coverage.append(sweep)

    def reindex_outer(self, idx):
        self.X, self.w, self.logL = self.X[idx], self.w[idx], self.logL[idx]
        self.paths = [p[idx] for p in self.paths]
        if self.Z is not None:
            self.Z = self.Z[idx]
        if self.S is not None:
            self.S = self.S[idx]
        self.W = np.full(len(idx), 1.0 / len(idx))

    def resample_outer(self, rng, threshold=0.5):
        M = self.shape[0]
        if self.outer_ess() < threshold * M:
            self.reindex_outer(systematic(self.W, M, rng))
            return True
        return False

    def resample_inner(self, rng, threshold=0.5):
        N = self.shape[2]
        ess = 1.0 / np.sum(self.w ** 2, axis=-1)
        done = []
        for m, g in zip(*np.where(ess < threshold * N)):
            if self.found[g]:
                continue
            idx = systematic(self.w[m, g], N, rng)
            self.X[m, g], self.logL[m, g] = self.X[m, g, idx], self.logL[m, g, idx]
            if self.S is not None:
                self.S[m, g] = self.S[m, g, idx]
            for p in self.paths:
                p[m, g] = p[m, g, idx]
            self.w[m, g] = 1.0 / N
            done.append((int(m), int(g)))
        return done

    def translate(self, targets, delta):
        """Shift the clouds and stored paths of `targets` by delta (M, len(targets), 2)."""
        t = list(targets)
        self.X[:, t] += delta[:, :, None, :]
        for p in self.paths:
            p[:, t] += delta[:, :, None, :]

    def recompute_negative(self, targets):
        """Re-evaluate the stored coverage along the translated paths (scheme A, 01 sec 2.2 step 3)."""
        t = list(targets)
        if not self.coverage or not t:
            return
        new = np.zeros(self.logL[:, t].shape)
        for sweep, p in zip(self.coverage, self.paths):
            new += sweep.log_miss(p[:, t])
        ratio = np.exp(new - self.logL[:, t])
        fac = (self.w[:, t] * ratio).sum(-1)
        for j, g in enumerate(t):
            self.mu[g] *= float(self.W @ fac[:, j])
        self.W = self.W * fac.prod(axis=1)
        self.W /= self.W.sum()
        self.w[:, t] = self.w[:, t] * ratio / fac[..., None]
        self.logL[:, t] = new
