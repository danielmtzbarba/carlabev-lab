"""One module per learner (ppo, dqn, sac, bc), each registering itself here."""

from carlabev_lab.core.algorithm import Algorithm
from carlabev_lab.core.registry import Registry

ALGORITHMS: Registry[type[Algorithm]] = Registry("algorithm")

# Importing the package registers every learner (after ALGORITHMS exists).
from carlabev_lab.algorithms import bc, dqn, ppo, sac, sac_discrete  # noqa: E402, F401
