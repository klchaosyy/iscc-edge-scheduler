"""A numerical model of sensing, transport, prefill and decode."""

from dataclasses import dataclass
from math import expm1, log1p

import numpy as np


@dataclass(frozen=True)
class Scenario:
    features: np.ndarray  # density, TFLOP/s, GiB, uplink Mbit/s per vehicle
    deadline_s: float


@dataclass(frozen=True)
class Decision:
    source: int
    shares: np.ndarray
    layers: int
    sensing_s: float


@dataclass(frozen=True)
class Outcome:
    status: str
    quality: float
    latency_s: float
    sensing_s: float
    distribution_s: float
    vehicle_stage_s: float
    edge_prefill_s: float
    decode_s: float

    @property
    def efficiency(self) -> float:
        return self.quality / self.latency_s if self.status == "success" else 0.0


@dataclass(frozen=True)
class Simulator:
    total_layers: int = 32
    edge_tflops: float = 300.0
    edge_memory_gib_s: float = 1500.0
    d2d_mbps: float = 50.0
    weight_mb_per_layer: float = 400.0
    kv_mb_per_token_layer: float = 0.128
    input_mb_per_token: float = 0.002
    raw_mb_per_token_equivalent: float = 1.0
    tflop_per_token_layer: float = 0.1
    output_tokens: int = 50
    min_sensing_s: float = 0.1
    max_sensing_s: float = 5.0

    def simulate(self, scenario: Scenario, decision: Decision) -> Outcome:
        vehicles = scenario.features
        shares = decision.shares
        if shares.shape != (len(vehicles),) or not np.all(np.isfinite(shares)):
            raise ValueError("Shares must contain one finite value per vehicle.")
        if np.any(shares < 0) or not np.isclose(shares.sum(), 1.0):
            raise ValueError("Shares must be nonnegative and sum to 1.")
        if not 0 <= decision.source < len(vehicles):
            raise ValueError("Source vehicle is out of range.")
        if not 0 <= decision.layers < self.total_layers:
            raise ValueError("Vehicle prefill layer count is out of range.")
        if not self.min_sensing_s <= decision.sensing_s <= self.max_sensing_s:
            raise ValueError("Sensing duration is out of range.")

        density, compute, memory, uplink = vehicles.T
        quality = -expm1(-0.5 * density[decision.source]) * (
            log1p(10.0 * decision.sensing_s) / log1p(10.0 * self.max_sensing_s)
        )
        input_tokens = 1000.0 * quality
        assigned_tokens = shares * input_tokens
        layers = decision.layers

        if layers == 0:
            # All input goes directly from the source to the roadside unit.
            distribution_s = 0.0
            vehicle_stage_s = (
                input_tokens * self.raw_mb_per_token_equivalent * 8.0
                / uplink[decision.source]
            )
            out_of_memory = False
        else:
            distribution = assigned_tokens * self.input_mb_per_token * 8.0 / self.d2d_mbps
            distribution[decision.source] = 0.0
            distribution_s = float(distribution.max())

            prefill = assigned_tokens * layers * self.tflop_per_token_layer / compute
            kv_mb = assigned_tokens * layers * self.kv_mb_per_token_layer
            upload = kv_mb * 8.0 / uplink
            vehicle_stage_s = float(np.max(prefill + upload))
            required_mb = layers * self.weight_mb_per_layer + kv_mb
            out_of_memory = bool(np.any((shares > 0) & (required_mb > memory * 1024.0)))

        edge_prefill_s = (
            input_tokens * (self.total_layers - layers) * self.tflop_per_token_layer
            / self.edge_tflops
        )
        decoder_mb = self.output_tokens * self.weight_mb_per_layer + (
            self.kv_mb_per_token_layer
            * (self.output_tokens * input_tokens + 0.5 * self.output_tokens**2)
        )
        decode_s = self.total_layers * decoder_mb / (self.edge_memory_gib_s * 1024.0)
        latency_s = (
            decision.sensing_s + distribution_s + vehicle_stage_s + edge_prefill_s + decode_s
        )

        status = "success"
        if out_of_memory:
            status = "oom"
        elif latency_s > scenario.deadline_s:
            status = "timeout"
        return Outcome(
            status, quality, float(latency_s), decision.sensing_s, distribution_s,
            float(vehicle_stage_s), edge_prefill_s, decode_s,
        )
