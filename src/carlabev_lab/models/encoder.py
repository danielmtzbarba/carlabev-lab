import numpy as np
import torch
from torch import nn

CONVOLUTIONS = ((8, 4), (4, 2), (3, 1))


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class CnnEncoder(nn.Module):
    """Convolutions and one linear layer, sized from the observation shape."""

    def __init__(self, obs_shape, channels, features: int, scale: float):
        super().__init__()
        self.scale = scale
        layers, inputs = [], obs_shape[0]
        for outputs, (kernel, stride) in zip(channels, CONVOLUTIONS, strict=False):
            layers += [
                layer_init(nn.Conv2d(inputs, outputs, kernel, stride)),
                nn.ReLU(),
            ]
            inputs = outputs
        layers.append(nn.Flatten())
        with torch.no_grad():
            flat = nn.Sequential(*layers)(torch.zeros(1, *obs_shape)).shape[1]
        layers += [layer_init(nn.Linear(flat, features)), nn.ReLU()]
        self.network = nn.Sequential(*layers)

    def forward(self, obs):
        obs = obs.float()
        return self.network(obs * self.scale if self.scale != 1.0 else obs)
