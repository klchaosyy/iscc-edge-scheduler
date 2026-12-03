"""Gymnasium environment for one scheduling decision per scenario."""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .model import Decision, Scenario, Simulator


class SchedulingEnv(gym.Env):
    def __init__(self, vehicles: int = 3, deadline_s: float = 10.0):
        super().__init__()
        if vehicles < 1 or not math.isfinite(deadline_s) or deadline_s <= 0:
            raise ValueError("Vehicle count and deadline must be positive.")
        self.vehicles = vehicles
        self.deadline_s = deadline_s
        self.simulator = Simulator()
        self.observation_space = spaces.Box(0, 1, (4 * vehicles + 1,), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, (2 * vehicles + 2,), dtype=np.float32)
        self.scenario: Scenario | None = None
        self._finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        size = self.vehicles
        weak = rng.random(size) < 0.10
        features = np.column_stack((
            rng.uniform(0.1, 5.0, size),
            np.where(weak, rng.uniform(5, 15, size), rng.uniform(20, 80, size)),
            np.where(weak, rng.uniform(2, 6, size), rng.uniform(8, 20, size)),
            np.where(weak, rng.uniform(1, 10, size), rng.uniform(50, 200, size)),
        ))
        features.setflags(write=False)
        self.scenario = Scenario(features, self.deadline_s)
        self._finished = False
        scaled = features / np.array([5.0, 80.0, 20.0, 200.0])
        deadline = self.deadline_s / (self.deadline_s + 20.0)
        observation = np.append(scaled.ravel(), deadline).astype(np.float32)
        return observation, {}

    def decode(self, action: np.ndarray) -> Decision:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not self.action_space.contains(action):
            raise ValueError("Expected a finite action in the declared Box.")
        n = self.vehicles
        source = int(np.argmax(action[:n]))
        weights = action[n:2 * n].astype(np.float64) + 1.0
        total_weight = weights.sum()
        shares = weights / total_weight if total_weight else np.full(n, 1.0 / n)
        layers = round((float(action[-2]) + 1.0) * (self.simulator.total_layers - 1) / 2.0)
        duration = self.simulator.max_sensing_s - self.simulator.min_sensing_s
        sensing = self.simulator.min_sensing_s + (float(action[-1]) + 1.0) * duration / 2.0
        return Decision(source, shares, layers, sensing)

    def step(self, action):
        if self.scenario is None or self._finished:
            raise RuntimeError("Reset the environment before making a scheduling decision.")
        result = self.simulator.simulate(self.scenario, self.decode(action))
        self._finished = True
        if result.status == "oom":
            reward = -5.0
        elif result.status == "timeout":
            reward = -min((result.latency_s - self.deadline_s) / self.deadline_s, 5.0)
        else:
            reward = 100.0 * result.efficiency
        info = {
            "status": result.status,
            "quality": result.quality,
            "latency_s": result.latency_s,
            "efficiency": result.efficiency,
        }
        return np.zeros(self.observation_space.shape, dtype=np.float32), reward, True, False, info
