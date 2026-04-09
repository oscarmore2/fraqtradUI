"""可选特征提取器（Stable-Baselines3 BaseFeaturesExtractor）。"""

from __future__ import annotations

import torch as th
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MlpFeaturesExtractor(BaseFeaturesExtractor):
    """将展平向量映射到固定维特征（默认 PPO 已含 MLP policy，此类供自定义网络宽度时使用）。"""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n = int(observation_space.shape[0])
        self.trunk = nn.Sequential(
            nn.Linear(n, 256),
            nn.ReLU(),
            nn.Linear(256, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.trunk(observations)
