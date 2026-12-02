"""
YOUR LEARNING ALGORITHM: a Deep Q-Network (DQN).

Fill in the four TODOs.  Everything else (parallel environments, replay
buffer, logging) is ready.  Run it with:

    python -m students_rl.train --stage 1 --algo student --steps 300000 --name my_dqn

Discrete actions: the battery setpoint is one of ACTIONS (fraction of full
power, + = charge).  Works for stage 1 (one house, several parallel copies of
the street) and stage 2 (all houses of one street share the network).

Called by students_rl.train with --algo student:
    policy = train(make_env, total_steps, out_dir, n_envs=...)
"""
import os
import time

import numpy as np
import torch
from torch import nn

ACTIONS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        # TODO 1: a multilayer perceptron obs_dim -> hidden -> hidden -> n_actions
        #   (nn.Sequential with nn.Linear layers and nn.ReLU between them).
        #   Output k is Q(s, ACTIONS[k]): the value of choosing action k in state s.
        self.net = None

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, obs_dim, size):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.n, self.i = size, 0, 0

    def add(self, o, a, r, o2, d):
        for k in range(len(o)):
            self.obs[self.i], self.act[self.i], self.rew[self.i] = o[k], a[k], r[k]
            self.next_obs[self.i], self.done[self.i] = o2[k], d[k]
            self.i = (self.i + 1) % self.size
            self.n = min(self.n + 1, self.size)

    def sample(self, batch):
        idx = np.random.randint(0, self.n, batch)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.act[idx]),
                torch.as_tensor(self.rew[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.done[idx]))


# ---------------------------------------------------------------------------
# Environment plumbing: present stage 1 and stage 2 the same way,
#   reset() -> obs (B, obs_dim);  step(actions (B,)) -> obs, rewards, dones, next_obs_for_learning
# ---------------------------------------------------------------------------
class Batched:
    def __init__(self, make_env, n_envs):
        probe = make_env()
        self.multi = hasattr(probe, "house_ids")        # stage 2: MultiHouseEnv
        if self.multi:
            self.env = probe
        else:
            import gymnasium as gym
            self.env = gym.vector.AsyncVectorEnv([make_env] * n_envs,
                                                 autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    def reset(self):
        if self.multi:
            return self.env.reset()
        return self.env.reset()[0]

    def step(self, actions):
        if self.multi:
            o2, r, done, _ = self.env.step(actions)
            d = np.full(len(r), float(done))
            learn_o2 = o2
            if done:
                o2 = self.env.reset()
            # an episode that ends because time ran out is not a terminal state
            return o2, r, np.zeros_like(d), learn_o2
        o2, r, term, trunc, info = self.env.step(actions[:, None])
        learn_o2 = o2.copy()
        if "final_obs" in info:                         # SAME_STEP autoreset: o2 is already the reset obs
            for k in np.where(term | trunc)[0]:
                learn_o2[k] = info["final_obs"][k]
        return o2, r, term.astype(np.float32), learn_o2


def train(make_env, total_steps, out_dir, n_envs=8, gamma=0.99, lr=1e-3, batch=256,
          buffer_size=200_000, eps_start=1.0, eps_end=0.05, eps_fraction=0.3,
          target_every=2000, learn_starts=5000, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    env = Batched(make_env, n_envs)
    obs = env.reset()
    q = QNetwork(obs.shape[1], len(ACTIONS))
    q_target = QNetwork(obs.shape[1], len(ACTIONS))
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buf = ReplayBuffer(obs.shape[1], buffer_size)

    steps, updates, t0, ret, log = 0, 0, time.time(), [], []
    while steps < total_steps:
        # --- act: epsilon-greedy ---------------------------------------------
        eps = max(eps_end, eps_start - (eps_start - eps_end) * steps / (eps_fraction * total_steps))
        # TODO 2: epsilon-greedy.  For each row of obs: with probability eps pick a
        #   random action index, otherwise the index with the largest Q value.
        #   Use torch.no_grad() when you only evaluate the network.
        a_idx = np.random.randint(0, len(ACTIONS), len(obs))
        obs2, r, term, learn_obs2 = env.step(ACTIONS[a_idx])
        buf.add(obs, a_idx, r, learn_obs2, term)
        obs = obs2
        steps += len(a_idx)
        ret.append(float(np.mean(r)))

        # --- learn: one gradient step per environment step --------------------
        if buf.n >= learn_starts:
            o, a, rr, o2, d = buf.sample(batch)
            # TODO 3: the Bellman target and the loss.
            #   target = r + gamma * (1 - done) * max_a' Q_target(s', a')   (no gradient!)
            #   pred   = Q(s, a) for the action that was actually taken (hint: .gather)
            #   loss   = Huber loss between pred and target (nn.functional.smooth_l1_loss)
            loss = None
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
            updates += 1
            # TODO 4: every target_every updates, copy the weights of q into q_target.
            #   Why do we need a second, slowly updated network at all?

        if len(ret) == 2000:
            log.append(dict(steps=steps, eps=eps, mean_reward_per_step=float(np.mean(ret)),
                            minutes=(time.time() - t0) / 60))
            print(f"[{steps:>9} steps, {log[-1]['minutes']:.1f} min] eps {eps:.2f} "
                  f"mean reward/step {log[-1]['mean_reward_per_step']:.4f}", flush=True)
            ret = []
            torch.save(q.state_dict(), os.path.join(out_dir, "qnet.pt"))

    torch.save(q.state_dict(), os.path.join(out_dir, "qnet.pt"))

    def policy(o):
        o = np.atleast_2d(np.asarray(o, dtype=np.float32))
        with torch.no_grad():
            a = ACTIONS[q(torch.as_tensor(o)).argmax(1).numpy()]
        return a if len(a) > 1 else a[0]
    return policy
