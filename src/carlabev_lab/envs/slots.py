import gymnasium as gym


class SlotOptions(gym.Wrapper):
    """Give each slot of one vector reset its own options."""

    def __init__(self, env: gym.Env, slot: int):
        super().__init__(env)
        self.slot = slot

    def reset(self, *, seed=None, options=None):
        if options and "per_slot" in options:
            options = dict(options["per_slot"][self.slot])
        return self.env.reset(seed=seed, options=options)
