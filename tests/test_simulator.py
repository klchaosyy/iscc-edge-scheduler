import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from iscc.cli import baselines
from iscc.env import SchedulingEnv
from iscc.model import Decision, Scenario, Simulator


class SchedulingTests(unittest.TestCase):
    def test_gym_contract_and_seeded_replay(self):
        env = SchedulingEnv(5, 40.0)
        check_env(env, warn=True)
        first, _ = env.reset(seed=42)
        first_features = env.scenario.features
        second, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_features, env.scenario.features)
        self.assertTrue(env.observation_space.contains(second))
        third, _ = env.reset(seed=43)
        self.assertFalse(np.array_equal(second, third))

    def test_action_can_express_exact_edge_and_single_vehicle_modes(self):
        env = SchedulingEnv(3)
        raw = np.array([1, 0, 0, 1, -1, -1, -1, 0], dtype=np.float32)
        decision = env.decode(raw)
        self.assertEqual(decision.source, 0)
        self.assertEqual(decision.layers, 0)
        np.testing.assert_array_equal(decision.shares, [1, 0, 0])
        raw[3:6] = -1
        np.testing.assert_allclose(env.decode(raw).shares, [1 / 3] * 3)

    def test_edge_only_skips_vehicle_memory_and_distribution(self):
        scenario = Scenario(np.array([[1, 5, 2, 10], [2, 60, 16, 100.0]]), 100.0)
        simulator = Simulator()
        for decision in baselines(scenario, simulator).values():
            self.assertAlmostEqual(decision.shares.sum(), 1.0)
        edge = baselines(scenario, simulator)["edge_only"]
        result = simulator.simulate(scenario, edge)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.distribution_s, 0.0)
        self.assertGreater(result.edge_prefill_s, 0.0)
        self.assertGreater(result.vehicle_stage_s, 0.0)

    def test_status_and_efficiency_distinguish_failures(self):
        features = np.array([[1, 5, 2, 10], [2, 60, 16, 100.0]])
        simulator = Simulator()
        oom = simulator.simulate(Scenario(features, 500.0), Decision(0, np.array([1, 0]), 31, 1.0))
        timeout = simulator.simulate(Scenario(features, 0.1), Decision(1, np.array([0, 1]), 0, 1.0))
        success = simulator.simulate(Scenario(features, 500.0), Decision(1, np.array([0, 1]), 0, 1.0))
        self.assertEqual((oom.status, timeout.status, success.status), ("oom", "timeout", "success"))
        self.assertEqual((oom.efficiency, timeout.efficiency), (0.0, 0.0))
        self.assertAlmostEqual(success.efficiency, success.quality / success.latency_s)

    def test_unallocated_vehicle_does_not_consume_memory(self):
        features = np.array([[1, 5, 2, 10], [2, 60, 16, 100.0]])
        decision = Decision(1, np.array([0, 1]), 16, 1.0)
        outcome = Simulator().simulate(Scenario(features, 500.0), decision)
        self.assertEqual(outcome.status, "success")
