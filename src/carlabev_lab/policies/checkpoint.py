"""A policy from any learner's checkpoint, chosen by its model config."""

from pathlib import Path

import torch

from carlabev_lab.models.actor_critic import HEADS, build_actor_critic
from carlabev_lab.models.q_network import QNetwork
from carlabev_lab.models.sac import SACNetwork
from carlabev_lab.models.sac_discrete import SACDiscreteNetwork
from carlabev_lab.policies.actor import ActorPolicy
from carlabev_lab.policies.categorical import CategoricalPolicy
from carlabev_lab.policies.greedy import GreedyPolicy
from carlabev_lab.policies.squashed import SquashedGaussianPolicy


def load_policy(checkpoint: Path, *, device: str, deterministic: bool = True):
    """A policy and its training step, without building any environment.

    Loaded to the CPU first: a resumable checkpoint (last.pt) may also hold a
    replay memory of several GiB, which must not go to the GPU.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["model_config"]
    kind, policy_id = config["kind"], str(checkpoint)
    if kind in HEADS:  # PPO's actor-critics
        model = build_actor_critic(config)
    elif kind == "q":
        if not deterministic:
            raise ValueError(
                "A Q-network has no stochastic policy: evaluate it deterministically"
            )
        model = QNetwork(config)
    elif kind == "sac":
        model = SACNetwork(config)
    elif kind == "sac_discrete":
        model = SACDiscreteNetwork(config)
    else:
        raise ValueError(f"Unknown model kind {kind!r} in {checkpoint}")
    model.load_state_dict(state["model"])
    model.to(device).eval()
    if kind in HEADS:
        policy = ActorPolicy(model, policy_id, deterministic=deterministic)
    elif kind == "q":
        policy = GreedyPolicy(model, policy_id)
    elif kind == "sac":
        policy = SquashedGaussianPolicy(model, policy_id, deterministic=deterministic)
    else:
        policy = CategoricalPolicy(model, policy_id, deterministic=deterministic)
    return policy, state["global_step"]
