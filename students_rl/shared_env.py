"""
Stage 2: every house on the street runs the same learned policy.

Two interfaces over the same street:

``MultiHouseEnv``  (for your own algorithm)
    obs = env.reset()                      # shape (n_houses, obs_dim)
    obs, rewards, done, infos = env.step(actions)   # actions shape (n_houses,)
    Row i of obs / rewards / infos belongs to house ``env.house_ids[i]``.
    Every house uses the same network: just treat the house axis as a batch.

``StreetVecEnv``  (for stable-baselines3)
    Each house looks like one copy of a normal environment, so SB3's PPO
    trains one shared policy on the experience of all houses:
        model = PPO("MlpPolicy", StreetVecEnv("scenarios/street_12", reward_fn=...))

Things to think about (they are the interesting part of stage 2):
  * When the policy changes, every neighbour changes too: the problem moves
    while you learn it.
  * Houses differ (PV size, battery, position on the street): the observation
    has to tell the policy which house it is controlling.
  * A reward based on the street's voltage pays a house for its neighbours'
    effort (free riding); a purely selfish reward may ignore the street.
"""
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import gymnasium as gym

from students_rl.bundle import load_bundle
from students_rl.env import action_to_setpoint_mw, day_ranges, default_observation, default_reward
from students_rl.street import Street


class MultiHouseEnv:
    def __init__(self, bundle_path, reward_fn=None, observation_fn=None, episode_days=1, split="train",
                 learning_houses="all", random_initial_soc=True, utility=None, seed=None):
        """
        learning_houses: "all", or a list of house ids that use the policy
            (the others follow the duilio policy).
        """
        self.bundle = load_bundle(bundle_path)
        self.street = Street(self.bundle, utility)
        self.reward_fn = reward_fn or default_reward
        self.observation_fn = observation_fn or default_observation
        self.house_ids = list(self.street.ids) if learning_houses == "all" else list(learning_houses)
        self.random_initial_soc = random_initial_soc
        self.episode_steps = int(episode_days * self.bundle.steps_per_day)
        self.start_days = day_ranges(self.bundle, split, self.episode_steps)
        self.rng = np.random.default_rng(seed)
        self.n = len(self.house_ids)
        self.obs_dim = self.reset().shape[1] if self.n else 0

    def reset(self, day=None, initial_soc_percent=None):
        if day is None:
            day = int(self.rng.choice(self.start_days))
        socs = None
        if initial_soc_percent is not None:
            socs = {h: float(initial_soc_percent) for h in self.street.ids}
        elif self.random_initial_soc:
            socs = {h: float(self.rng.uniform(10, 90)) for h in self.street.ids}
        self.k0 = day * self.bundle.steps_per_day
        self.street.reset(self.k0, socs)
        return self._observe()

    def step(self, actions):
        actions = np.asarray(actions, dtype=float).reshape(self.n)
        setpoints = {h: action_to_setpoint_mw(a, self.street.ent[h]) for h, a in zip(self.house_ids, actions)}
        infos_by_house, converged = self.street.step(setpoints)
        infos = []
        rewards = np.zeros(self.n, dtype=np.float32)
        for i, h in enumerate(self.house_ids):
            info = infos_by_house[h]
            info["action"] = float(actions[i])
            info["street"] = infos_by_house          # every house's info, for cooperative rewards
            rewards[i] = float(self.reward_fn(info)) if converged else -100.0
            infos.append(info)
        done = (not converged) or self.street.k >= self.k0 + self.episode_steps
        return self._observe(), rewards, done, infos

    def _observe(self):
        if not self.n:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([np.asarray(self.observation_fn(self.street.observation_info(h)), dtype=np.float32)
                         for h in self.house_ids])


class StreetVecEnv(VecEnv):
    """stable-baselines3 view of MultiHouseEnv: one sub-environment per house."""

    def __init__(self, bundle_path, **kwargs):
        self.env = MultiHouseEnv(bundle_path, **kwargs)
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.env.obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        super().__init__(self.env.n, obs_space, act_space)
        self.n_houses = self.env.n
        self._actions = None

    def reset(self):
        return self.env.reset()

    def step_async(self, actions):
        self._actions = np.asarray(actions).reshape(self.num_envs)

    def step_wait(self):
        obs, rewards, done, infos = self.env.step(self._actions)
        dones = np.full(self.num_envs, done)
        infos = [{k: v for k, v in i.items() if k != "street"} for i in infos]
        if done:
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs[i]
                infos[i]["TimeLimit.truncated"] = infos[i]["converged"]
            obs = self.env.reset()
        return obs, rewards, dones, infos

    def close(self):
        pass

    def seed(self, seed=None):
        self.env.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.env, attr_name)] * len(self._indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.env, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.env, method_name)(*args, **kwargs)] * len(self._indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._indices(indices))

    def _indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices


def _street_worker(remote, parent_remote, bundle_path, kwargs):
    parent_remote.close()
    env = StreetVecEnv(bundle_path, **kwargs)
    try:
        while True:
            try:
                cmd, data = remote.recv()
            except (EOFError, KeyboardInterrupt):   # the main process went away
                break
            if cmd == "step":
                env.step_async(data)
                remote.send(env.step_wait())
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "seed":
                remote.send(env.seed(data))
            elif cmd == "close":
                break
    finally:
        remote.close()


class ParallelStreetVecEnv(VecEnv):
    """Several independent streets, one process each, seen by stable-baselines3
    as one VecEnv with (streets x houses) sub-environments.  All houses of all
    streets share the same policy."""

    def __init__(self, bundle_path, n_streets, seed=0, **kwargs):
        import multiprocessing as mp
        ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
        self.remotes, self.processes = [], []
        for i in range(n_streets):
            remote, work_remote = ctx.Pipe()
            p = ctx.Process(target=_street_worker, daemon=True,
                            args=(work_remote, remote, bundle_path, dict(kwargs, seed=seed + 1000 * i)))
            p.start()
            work_remote.close()
            self.remotes.append(remote)
            self.processes.append(p)
        probe = MultiHouseEnv(bundle_path, **kwargs)
        self.n_houses = probe.n
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(probe.obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        super().__init__(n_streets * self.n_houses, obs_space, act_space)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes])

    def step_async(self, actions):
        actions = np.asarray(actions).reshape(len(self.remotes), self.n_houses)
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))

    def step_wait(self):
        results = [r.recv() for r in self.remotes]
        obs, rewards, dones, infos = zip(*results)
        return (np.concatenate(obs), np.concatenate(rewards), np.concatenate(dones),
                [i for street in infos for i in street])

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.processes:
            p.join()

    def seed(self, seed=None):
        for i, r in enumerate(self.remotes):
            r.send(("seed", None if seed is None else seed + 1000 * i))
        return [x for r in self.remotes for x in r.recv()]

    def get_attr(self, attr_name, indices=None):
        n = self.num_envs if indices is None else len([indices] if isinstance(indices, int) else indices)
        if attr_name == "render_mode":
            return [None] * n
        raise NotImplementedError("ParallelStreetVecEnv has no per-house attributes")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = self.num_envs if indices is None else len([indices] if isinstance(indices, int) else indices)
        return [False] * n


def make_street_vec_env(bundle_path, n_streets=1, **kwargs):
    """Stage 2 for stable-baselines3: one street in-process, or several in parallel."""
    if n_streets <= 1:
        return StreetVecEnv(bundle_path, **kwargs)
    return ParallelStreetVecEnv(bundle_path, n_streets, **kwargs)
