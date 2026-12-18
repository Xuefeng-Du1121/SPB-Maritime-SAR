"""PVF-greedy as run by the anchor paper: ParamGreedy and unit_velocity copied verbatim from
paper/scripts/eval_misspec.py of the release repository (peva-release-eaai)."""
import numpy as np


def unit_velocity(delta, speed):
    delta = np.asarray(delta, dtype=np.float64)
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    return (delta / np.maximum(norm, 1e-12) * speed).astype(np.float64)


class ParamGreedy:
    """classical_policies.PVFGreedy with explicit travel scale and exclusion radius."""

    def __init__(self, travel_m, exclusion_m):
        self.travel_m, self.exclusion_m = travel_m, exclusion_m

    def reset(self, observation):
        return None

    def act(self, observation, cfg, state=None):
        points = np.asarray(observation["prior_grid_m"], dtype=np.float64)
        positions = np.asarray(observation["positions_m"], dtype=np.float64)
        available = np.asarray(observation["value_density"], dtype=np.float64).copy()
        actions = []
        for position in positions:
            distance = np.linalg.norm(points - position, axis=1)
            score = available / (1 + distance / self.travel_m)
            selected = int(np.argmax(score))
            actions.append(points[selected] - position)
            radius2 = np.sum((points - points[selected]) ** 2, axis=1)
            available *= 1 - np.exp(-radius2 / (2 * self.exclusion_m ** 2))
        return unit_velocity(np.asarray(actions), cfg.speed_mps)
