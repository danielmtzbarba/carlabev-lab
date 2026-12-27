"""Time the learner side of the off-policy learners on this machine's device.

For each learner it measures, at the paper's observation size and with the
real learner and replay classes (synthetic binary frames, no simulator):

- sample: one replay batch ready on the device (gather, copy, decode there);
- update: one gradient step on that batch;
- act: exploration actions for one vector step;
- insert: adding one vector step to the replay.

The learner's cost per vector step is
``insert + act + updates_per_vector_step * (sample + update)``.
With ``--env-step-ms`` (the simulator's time per vector step, measured
separately on the same machine) it also projects hours per run.

    uv run --locked python tools/bench_off_policy.py --out bench/off_policy.json
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.core.algorithm import TrainContext

SPACES = {
    "dqn": gym.spaces.Discrete(30),
    "sac_discrete": gym.spaces.Discrete(30),
    "sac": gym.spaces.Box(-1.0, 1.0, (2,), np.float32),
}


class Envs:
    """Only the attributes a learner reads when it is built."""

    def __init__(self, num_envs, obs_shape, action_space):
        self.num_envs = num_envs
        self.single_observation_space = gym.spaces.Box(0.0, 1.0, obs_shape, np.float32)
        self.single_action_space = action_space


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--algorithms", nargs="+", default=list(SPACES))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument("--obs", type=int, nargs=3, default=[28, 128, 128])
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--rows", type=int, default=1_000, help="vector steps stored")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="learner parameter, e.g. batch_size=128 or train_every_env_steps=8",
    )
    parser.add_argument(
        "--env-step-ms", type=float, help="simulator ms per vector step"
    )
    parser.add_argument("--total-timesteps", type=int, default=10_002_944)
    parser.add_argument("--out", type=Path)
    return parser.parse_args(argv)


def timed(fn, repeats, warmup, device):
    """Mean milliseconds per call, after warm-up, with the device synchronised."""
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync()
    return (time.perf_counter() - started) / repeats * 1e3


def fill(learner, rows, rng):
    """Store ``rows`` vector steps of random binary frame stacks, one-frame shifts
    apart within each episode, as the simulator produces them."""
    replay = learner.replay
    n, k = learner.num_envs, replay.frame_stack
    frame_shape = (n, *replay.frame_shape)
    frames = [(rng.random(frame_shape) < 0.1).astype(np.float32) for _ in range(k + 8)]
    window = [frames[0]] * k
    zeros = np.zeros(n, bool)
    for t in range(rows):
        obs = np.concatenate(window, axis=1)
        window = [*window[1:], frames[(t + 1) % len(frames)]]
        replay.add(
            obs,
            learner.random_actions(),
            np.zeros(n, np.float32),
            zeros,
            zeros,
            np.concatenate(window, axis=1),
        )
    return np.concatenate(window, axis=1)


def bench(name, args):
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    cls = ALGORITHMS.get(name)
    params = cls.Params(
        buffer_frames=args.num_envs * args.rows, verify_steps=0, **overrides
    )
    rng = np.random.default_rng(0)
    context = TrainContext(
        rng,
        args.device,
        envs=Envs(args.num_envs, tuple(args.obs), SPACES[name]),
        frame_stack=args.frame_stack,
    )
    learner = cls(params, context)
    last = fill(learner, args.rows, rng)
    obs = torch.as_tensor(last, device=args.device)
    batch = learner.sample()
    zeros = np.zeros(args.num_envs, bool)
    actions = learner.random_actions()
    rewards = np.zeros(args.num_envs, np.float32)

    def insert():
        learner.replay.add(last, actions, rewards, zeros, zeros, last)

    result = {
        "sample_ms": timed(learner.sample, args.repeats, args.warmup, args.device),
        "update_ms": timed(
            lambda: learner.update(batch), args.repeats, args.warmup, args.device
        ),
        "act_ms": timed(
            lambda: learner.act(obs), args.repeats, args.warmup, args.device
        ),
        "insert_ms": timed(insert, args.repeats, args.warmup, args.device),
    }
    updates = args.num_envs * params.gradient_steps / params.train_every_env_steps
    learner_ms = (
        result["insert_ms"]
        + result["act_ms"]
        + updates * (result["sample_ms"] + result["update_ms"])
    )
    vector_steps = args.total_timesteps / args.num_envs
    result |= {
        "updates_per_vector_step": updates,
        "learner_ms_per_vector_step": learner_ms,
        "learner_hours_per_run": vector_steps * learner_ms / 3.6e6,
        "batch_size": params.batch_size,
    }
    if args.env_step_ms is not None:
        total_ms = learner_ms + args.env_step_ms
        result["hours_per_run"] = vector_steps * total_ms / 3.6e6
        result["env_steps_per_second"] = args.num_envs * 1e3 / total_ms
    return result


def main(argv=None):
    args = parse(argv)
    report = {
        "device": args.device,
        "device_name": (
            torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu"
        ),
        "torch": torch.__version__,
        "num_envs": args.num_envs,
        "obs": args.obs,
        "total_timesteps": args.total_timesteps,
        "env_step_ms": args.env_step_ms,
        "overrides": args.set,
        "learners": {name: bench(name, args) for name in args.algorithms},
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return report


if __name__ == "__main__":
    main()
