"""Train a scheduler and evaluate paired scenarios against transparent baselines."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .env import SchedulingEnv
from .model import Decision, Scenario, Simulator


def baselines(scenario: Scenario, simulator: Simulator) -> dict[str, Decision]:
    density, compute, _, uplink = scenario.features.T
    source = int(np.argmax(density))
    size = len(density)
    one = np.zeros(size)
    one[source] = 1.0
    equal = np.full(size, 1.0 / size)
    # Inverse modeled cost per token, at the baseline's fixed cut.
    inverse_cost = 1.0 / (
        simulator.tflop_per_token_layer / compute
        + 8.0 * simulator.kv_mb_per_token_layer / uplink
    )
    weighted = inverse_cost / inverse_cost.sum()
    candidates = (
        Decision(source, one if layers == 0 else weighted, layers, sensing)
        for layers in (0, 2, 4, 8, 12)
        for sensing in (0.1, 0.25, 0.5, 1.0, 2.0)
    )
    grid = max(candidates, key=lambda choice: simulator.simulate(scenario, choice).efficiency)
    return {
        "edge_only": Decision(source, one, 0, 1.0),
        "source_only_prefill": Decision(source, one, 8, 1.0),
        "equal_split": Decision(source, equal, 8, 1.0),
        "capacity_weighted": Decision(source, weighted, 8, 1.0),
        "capacity_grid_search": grid,
    }


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    env = Monitor(SchedulingEnv(args.vehicles, args.deadline))
    model = PPO(
        "MlpPolicy", env, seed=args.seed, device="cpu",
        n_steps=512, batch_size=64, learning_rate=3e-4, gamma=0.0,
        policy_kwargs={"net_arch": [64, 64]}, verbose=0,
    )
    model.learn(total_timesteps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    metadata = {
        "vehicles": args.vehicles, "deadline_s": args.deadline, "seed": args.seed,
        "training_steps_requested": args.steps, "training_steps": model.num_timesteps,
        "stable_baselines3": version("stable-baselines3"), "gymnasium": version("gymnasium"),
        "numpy": version("numpy"), "torch": version("torch"),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Trained {model.num_timesteps} steps. Saved {args.output}.")


def evaluate(args):
    env = SchedulingEnv(args.vehicles, args.deadline)
    model = None
    if args.model:
        from stable_baselines3 import PPO

        model = PPO.load(args.model, env=env, device="cpu")

    rows = []
    for offset in range(args.scenarios):
        seed = args.seed + offset
        observation, _ = env.reset(seed=seed)
        scenario = env.scenario
        decisions = baselines(scenario, env.simulator)
        if model is not None:
            action, _ = model.predict(observation, deterministic=True)
            ppo = env.decode(action)
            decisions["ppo"] = ppo
            decisions["ppo_fixed_sensing"] = replace(ppo, sensing_s=1.0)
            decisions["ppo_fixed_cut"] = replace(ppo, layers=8)
            decisions["ppo_equal_shares"] = replace(
                ppo, shares=np.full(args.vehicles, 1.0 / args.vehicles),
            )
        for policy, decision in decisions.items():
            outcome = env.simulator.simulate(scenario, decision)
            rows.append({
                "seed": seed, "policy": policy, "source": decision.source,
                "layers": decision.layers, "shares": json.dumps(decision.shares.tolist()),
                **asdict(outcome), "efficiency": outcome.efficiency,
            })

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scenarios.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for policy in decisions:
        selected = [row for row in rows if row["policy"] == policy]
        latency = [row["latency_s"] for row in selected]
        counts = {status: sum(row["status"] == status for row in selected)
                  for status in ("success", "timeout", "oom")}
        summary[policy] = {
            **counts,
            "success_rate": counts["success"] / len(selected),
            "mean_quality": float(np.mean([row["quality"] for row in selected])),
            "mean_latency_s": float(np.mean(latency)),
            "p95_latency_s": float(np.percentile(latency, 95)),
            "mean_efficiency": float(np.mean([row["efficiency"] for row in selected])),
        }
    report = {
        "vehicles": args.vehicles, "deadline_s": args.deadline, "scenarios": args.scenarios,
        "seed_start": args.seed, "metrics": summary,
    }
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train a PPO policy on CPU")
    train_parser.add_argument("--steps", type=positive_int, default=32768)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--output", type=Path, default=Path("runs/ppo.zip"))

    eval_parser = commands.add_parser("evaluate", help="evaluate on shared seeded scenarios")
    eval_parser.add_argument("--model", type=Path, help="optional checkpoint produced by train")
    eval_parser.add_argument("--scenarios", type=positive_int, default=128)
    eval_parser.add_argument("--seed", type=int, default=1000)
    eval_parser.add_argument("--output", type=Path, default=Path("runs/evaluation"))

    for command in (train_parser, eval_parser):
        command.add_argument("--vehicles", type=positive_int, default=3)
        command.add_argument("--deadline", type=float, default=10.0)

    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.command == "train":
        train(args)
    else:
        evaluate(args)
