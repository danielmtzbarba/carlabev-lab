"""One module per learner (ppo, dqn, sac, bc), each registering itself here."""

from carlabev_lab.core.algorithm import Algorithm
from carlabev_lab.core.registry import Registry

ALGORITHMS: Registry[type[Algorithm]] = Registry("algorithm")
