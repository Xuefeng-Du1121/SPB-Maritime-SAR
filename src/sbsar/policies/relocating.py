"""Fair versions of the belief-independent IAMSAR patterns (02 sec 6.3): after every new confirmed detection the
datum is recomputed from the current value field (that is, from the posterior of the belief in use) and the
pattern restarts around it. Requires SPBSearchEnv(expose_confirmations=True), which adds the public list of
confirmed target ids to the observation; the shared coverage service already uplinks these ids."""
from __future__ import annotations

from .paper_planners import ExpandingSquare, SectorSearch


class _Relocating:
    def reset(self, obs):
        super().reset(obs)
        self.n_confirmed = len(obs["confirmed_ids"])
        self.relocations = 0

    def act(self, obs, cfg, state=None):
        n = len(obs["confirmed_ids"])
        if n > self.n_confirmed and n < cfg.n_targets:
            self.paths, self.idx = None, None  # rebuild around the value-weighted centroid of the current field
            self.relocations += 1
        self.n_confirmed = n
        return super().act(obs, cfg, state)


class RelocatingSectorSearch(_Relocating, SectorSearch):
    name = "sector-search-reloc"


class RelocatingExpandingSquare(_Relocating, ExpandingSquare):
    name = "expanding-square-reloc"