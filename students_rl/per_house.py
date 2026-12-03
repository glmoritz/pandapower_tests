"""
Stage 2 with one policy per house (independent learners) instead of one
policy shared by every house.

stable-baselines3 trains a single PPO, but its network is 12 separate
networks (actor, critic and exploration noise), one per house: no weight is
shared.  Each observation row carries the house index in its last column, so
that shuffled minibatches still reach the right network.  The index is added
after VecNormalize, so it is never normalized.

What the houses still share: the observation and reward normalization
statistics (VecNormalize), the PPO hyper-parameters, and the advantage
normalization of each minibatch.
"""
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnvWrapper
import gymnasium as gym


def add_house_index(obs, n_houses):
    """Append the house index to a (n_envs, obs_dim) batch; rows are street-major."""
    obs = np.asarray(obs, dtype=np.float32)
    idx = (np.arange(len(obs)) % n_houses).astype(np.float32)[:, None]
    return np.concatenate([obs, idx], axis=1)


class HouseIndexWrapper(VecEnvWrapper):
    def __init__(self, venv, n_houses):
        low = np.append(venv.observation_space.low, 0.0).astype(np.float32)
        high = np.append(venv.observation_space.high, n_houses - 1).astype(np.float32)
        super().__init__(venv, observation_space=gym.spaces.Box(low, high, dtype=np.float32))
        self.n_houses = n_houses

    def reset(self):
        return add_house_index(self.venv.reset(), self.n_houses)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        for i, info in enumerate(infos):
            if "terminal_observation" in info:
                info["terminal_observation"] = np.append(info["terminal_observation"],
                                                         np.float32(i % self.n_houses))
        return add_house_index(obs, self.n_houses), rewards, dones, infos


def _mlp(n_in, arch, n_out):
    layers, last = [], n_in
    for h in arch:
        layers += [nn.Linear(last, h), nn.Tanh()]
        last = h
    layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


class PerHouseExtractor(nn.Module):
    """Routes every row to its house's networks.  Returns (latent_pi, latent_vf)
    with latent_pi = [action mean, house index] and latent_vf = value."""

    def __init__(self, obs_dim, n_houses, arch):
        super().__init__()
        self.n_houses = n_houses
        self.pi = nn.ModuleList(_mlp(obs_dim, arch, 1) for _ in range(n_houses))
        self.vf = nn.ModuleList(_mlp(obs_dim, arch, 1) for _ in range(n_houses))
        for nets, gain in ((self.pi, 0.01), (self.vf, 1.0)):
            for net in nets:
                for m in net:
                    if isinstance(m, nn.Linear):
                        nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                        nn.init.zeros_(m.bias)
                nn.init.orthogonal_(net[-1].weight, gain=gain)
        self.latent_dim_pi = 2
        self.latent_dim_vf = 1

    def _route(self, nets, features):
        x, idx = features[:, :-1], features[:, -1].round().long()
        out = torch.zeros(len(features), 1, dtype=features.dtype, device=features.device)
        for h in range(self.n_houses):
            rows = idx == h
            if rows.any():
                out[rows] = nets[h](x[rows])
        return out

    def forward_actor(self, features):
        return torch.cat([self._route(self.pi, features), features[:, -1:]], dim=1)

    def forward_critic(self, features):
        return self._route(self.vf, features)

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class PerHousePolicy(ActorCriticPolicy):
    def __init__(self, *args, n_houses=12, house_arch=(64, 64), **kwargs):
        self.n_houses = n_houses
        self.house_arch = list(house_arch)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self):
        self.mlp_extractor = PerHouseExtractor(self.features_dim - 1, self.n_houses, self.house_arch)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Identity()
        self.value_net = nn.Identity()
        self.log_std = nn.Parameter(torch.zeros(self.n_houses))      # one exploration noise per house
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        mean, idx = latent_pi[:, :1], latent_pi[:, 1].round().long()
        return self.action_dist.proba_distribution(mean, self.log_std[idx].unsqueeze(1))

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(n_houses=self.n_houses, house_arch=self.house_arch)
        return data
