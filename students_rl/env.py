"""
DuilioEnv (stage 1): one learning house on a street where everyone else
follows the duilio rule-based policy.

Each step (15 minutes):
  1. Copel decides, from last step's voltages, which houses may not export.
  2. The student's house applies the agent's action; the neighbours apply the
     duilio policy.  All houses run the same physics (household_core).
  3. A three-phase power flow gives the new voltages.
  4. ``reward_fn(info)`` turns what happened into a number.

Observation for step k: voltage from step k-1 (what the meter saw), plus SOC,
PV, load, price and time at step k.

Action: one number in [-1, 1]: +1 charge at full power, -1 discharge at full
power, 0 battery idle.  Whatever the battery does not take or give is
exchanged with the grid (unless Copel blocks the export, then PV is lost).
"""
import gymnasium as gym
import numpy as np

from students_rl.bundle import load_bundle
from students_rl.street import Street


OBS_NAMES = [
    "v_a_prev", "v_b_prev", "v_c_prev",     # (V - 1) * 10: 0.5 means 1.05 pu
    "curtailed_by_copel", "soc_frac", "pv_frac", "load_kw_div5",
    "hour_sin", "hour_cos", "import_price", "export_price", "weekend_or_holiday",
    "position_frac", "pv_kwp_div10", "battery_kwh_div10",
    # the street signal broadcast by Copel
    "street_v_max_prev", "street_frac_curtailed", "street_mean_soc",
]
OBS_INDEX = {n: i for i, n in enumerate(OBS_NAMES)}


def obs_hour(obs):
    """Hour of day (0..24) from a default observation (1-D or batch)."""
    obs = np.asarray(obs)
    return (np.degrees(np.arctan2(obs[..., OBS_INDEX["hour_sin"]], obs[..., OBS_INDEX["hour_cos"]])) / 15.0) % 24


def default_observation(o):
    """The observation vector given to the agent. Students may write their own."""
    h = o["hour"]
    v = o["v_prev_pu"]
    return np.array([
        (v["a"] - 1.0) * 10, (v["b"] - 1.0) * 10, (v["c"] - 1.0) * 10,
        float(o["curtailed_by_copel"]),
        o["soc_frac"],
        o["pv_kw"] / o["pv_kwp"],
        o["load_kw"] / 5.0,
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        o["import_price_brl_kwh"], o["export_price_brl_kwh"],
        float(o["is_weekend_or_holiday"]),
        o["position"] / o["n_houses"],
        o["pv_kwp"] / 10.0,
        o["battery_kwh_capacity"] / 10.0,
        (o["street_v_max_prev_pu"] - 1.0) * 10,
        o["street_frac_curtailed"],
        o["street_mean_soc_frac"],
    ], dtype=np.float32)


def default_reward(info):
    """Placeholder: minus the electricity bill and the revenue lost to Copel. Replace it."""
    return -(info["energy_cost_brl"] + info["lost_revenue_brl"])


def action_to_setpoint_mw(a, entity):
    a = float(np.clip(a, -1.0, 1.0))
    return a * (entity["MaxChargePower_MW"] if a > 0 else entity["MaxDischargePower_MW"])


def day_ranges(bundle, split, episode_steps):
    """Days an episode of ``episode_steps`` can start on, so that it ends inside ``split``."""
    n_days = len(bundle.timestamps) // bundle.steps_per_day
    train_days = int(bundle.meta["train_days"])
    lo, hi = {"train": (0, train_days), "eval": (train_days, n_days), "all": (0, n_days)}[split]
    need = -(-int(episode_steps) // bundle.steps_per_day)        # ceil, in days
    return [d for d in range(lo, hi) if d + need <= hi]


class DuilioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, bundle_path, reward_fn=None, observation_fn=None, episode_days=1,
                 split="train", student_policy="agent", random_initial_soc=True, utility=None):
        """
        Args:
            bundle_path: folder of the scenario bundle.
            reward_fn: function(info) -> float.  ``info`` is documented in
                ``Street.house_info``.
            observation_fn: function(obs_info) -> np.ndarray, see ``Street.observation_info``.
            episode_days: episode length in days.
            split: "train", "eval" (held-out days) or "all".
            student_policy: "agent" uses the action; "duilio" ignores it (baseline).
            random_initial_soc: start each episode with a random battery level.
            utility: overrides for Copel's curtailment rule (see street.DEFAULT_UTILITY).
        """
        super().__init__()
        self.bundle = load_bundle(bundle_path)
        self.street = Street(self.bundle, utility)
        self.student = self.bundle.student_house_id
        self.reward_fn = reward_fn or default_reward
        self.observation_fn = observation_fn or default_observation
        self.student_policy = student_policy
        self.random_initial_soc = random_initial_soc
        self.episode_steps = int(episode_days * self.bundle.steps_per_day)
        self.start_days = day_ranges(self.bundle, split, self.episode_steps)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        obs, _ = self.reset(seed=0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        day = options.get("day")
        if day is None:
            day = int(self.np_random.choice(self.start_days))
        if "initial_soc_percent" in options:
            soc = float(options["initial_soc_percent"])
        elif self.random_initial_soc:
            soc = float(self.np_random.uniform(10, 90))
        else:
            soc = None
        self.k0 = day * self.bundle.steps_per_day
        self.street.reset(self.k0, {self.student: soc} if soc is not None else None)
        return self._observe(), {}

    def step(self, action):
        a = float(np.asarray(action, dtype=float).reshape(-1)[0])
        setpoints = {}
        if self.student_policy == "agent":
            setpoints[self.student] = action_to_setpoint_mw(a, self.street.ent[self.student])
        infos, converged = self.street.step(setpoints)
        info = infos[self.student]
        info["action"] = a
        reward = float(self.reward_fn(info)) if converged else -100.0
        terminated = not converged
        truncated = self.street.k >= self.k0 + self.episode_steps
        return self._observe(), reward, terminated, truncated, info

    def _observe(self):
        return np.asarray(self.observation_fn(self.street.observation_info(self.student)), dtype=np.float32)
