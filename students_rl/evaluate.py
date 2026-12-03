"""
Evaluate a policy day by day and compare it with the duilio policy.

The evaluation days are simulated as one continuous run (the battery carries
over from one day to the next, as in real life); only the first day starts
from ``initial_soc_percent``.  Metrics are then computed per day.

A policy is any function ``policy(obs) -> action``:
  stage 1: obs has shape (obs_dim,), action is a number in [-1, 1]
  stage 2: obs has shape (n_houses, obs_dim), actions has shape (n_houses,)
Use ``policy=None`` for the duilio baseline.
"""
import numpy as np
import pandas as pd

from students_rl.bundle import load_bundle
from students_rl.env import DuilioEnv, day_ranges
from students_rl.shared_env import MultiHouseEnv


# Energy left in the battery at the end of the day is worth what it costs to
# buy it back at the cheapest tariff.  Without this, an agent "earns" money by
# simply emptying the battery it started the day with.
from students_rl.tariff import PRICE_BRL_KWH  # noqa: E402

STORED_ENERGY_VALUE_BRL_KWH = PRICE_BRL_KWH["fora_ponta"]


def _day_metrics(infos_per_step, house, soc0_kwh):
    v = np.array([i["v_max_pu"] for i in infos_per_step])
    last = infos_per_step[-1]
    dt = last["dt_h"]
    p = last["battery_kw"]
    soc_end = last["soc_kwh"] + (p * dt * 0.95 if p > 0 else p * dt / 0.90)
    bill = sum(i["energy_cost_brl"] for i in infos_per_step)
    stored_change = soc_end - soc0_kwh
    lost = sum(i["lost_revenue_brl"] for i in infos_per_step)
    fine = sum(i["copel_fine_brl"] for i in infos_per_step)
    return dict(
        house=house,
        bill_brl=bill,
        battery_change_kwh=stored_change,
        bill_adjusted_brl=bill - stored_change * STORED_ENERGY_VALUE_BRL_KWH,
        lost_to_copel_brl=lost,
        fine_brl=fine,
        # what the day really cost: bill (battery change valued), curtailed PV, Copel fine
        total_cost_brl=bill - stored_change * STORED_ENERGY_VALUE_BRL_KWH + lost + fine,
        curtailed_kwh=sum(i["curtailed_kwh"] for i in infos_per_step),
        hours_over_105=float((v > 1.05).sum()) * dt,
        v_max_pu=float(np.nanmax(v)),
        import_kwh=sum(i["import_kwh"] for i in infos_per_step),
        export_kwh=sum(i["export_kwh"] for i in infos_per_step),
    )


def _split_days(bundle, split):
    days = day_ranges(bundle, split, bundle.steps_per_day)
    return days[0], len(days)


def evaluate_stage1(bundle_path, policy=None, split="eval", reward_fn=None, observation_fn=None,
                    initial_soc_percent=50.0, keep_steps=False, continuous=True):
    """One row per day for the student's house. Returns (daily, steps).

    continuous=False simulates every day on its own, each starting at 0h with
    ``initial_soc_percent`` (like one-day training episodes)."""
    b = load_bundle(bundle_path)
    first, n_days = _split_days(b, split)
    kind = "duilio" if policy is None else "agent"
    if continuous:
        env = DuilioEnv(bundle_path, reward_fn=reward_fn, observation_fn=observation_fn, split=split,
                        episode_days=n_days, student_policy=kind, random_initial_soc=False)
        starts = [first]
    else:
        env = DuilioEnv(bundle_path, reward_fn=reward_fn, observation_fn=observation_fn, split=split,
                        student_policy=kind, random_initial_soc=False)
        starts = list(range(first, first + n_days))
    infos, rewards = [], []
    for day in starts:
        obs, _ = env.reset(options={"day": day, "initial_soc_percent": initial_soc_percent})
        done = False
        while not done:
            a = 0.0 if policy is None else policy(obs)
            obs, r, term, trunc, info = env.step(np.atleast_1d(np.asarray(a, dtype=np.float32)))
            infos.append(info)
            rewards.append(r)
            done = term or trunc
    rows, steps, spd = [], [], b.steps_per_day
    for j in range(0, len(infos), spd):
        day_infos, day = infos[j:j + spd], first + j // spd
        m = _day_metrics(day_infos, env.student, day_infos[0]["soc_kwh"])
        m.update(day=day, reward=float(sum(rewards[j:j + spd])))
        rows.append(m)
        if keep_steps:
            steps += [dict(day=day, **{k: v for k, v in i.items() if not isinstance(v, dict)},
                           **{f"v_{p}_pu": i["v_pu"][p] for p in "abc"}) for i in day_infos]
    return pd.DataFrame(rows), pd.DataFrame(steps)


def evaluate_stage2(bundle_path, policy=None, split="eval", reward_fn=None, observation_fn=None,
                    initial_soc_percent=50.0):
    """One row per (day, house). ``policy=None`` = every house on duilio."""
    b = load_bundle(bundle_path)
    first, n_days = _split_days(b, split)
    env = MultiHouseEnv(bundle_path, reward_fn=reward_fn, observation_fn=observation_fn, split=split,
                        episode_days=n_days, learning_houses="all" if policy is not None else [],
                        random_initial_soc=False)
    env.reset(day=first, initial_soc_percent=initial_soc_percent)
    per_house = {h: [] for h in env.street.ids}
    done = False
    while not done:
        if policy is not None:
            _, _, done, _ = env.step(policy(env._observe()))
        else:
            _, ok = env.street.step({})
            done = (not ok) or env.street.k >= env.k0 + env.episode_steps
        for h, i in env.street.last_infos.items():
            per_house[h].append(i)
    rows, spd = [], b.steps_per_day
    for h, infos in per_house.items():
        for j in range(0, len(infos), spd):
            day_infos = infos[j:j + spd]
            m = _day_metrics(day_infos, h, day_infos[0]["soc_kwh"])
            m["day"] = first + j // spd
            rows.append(m)
    return pd.DataFrame(rows)

def compare(daily_policy, daily_baseline):
    """Average per day: policy vs duilio, for the columns that matter."""
    cols = ["total_cost_brl", "bill_adjusted_brl", "lost_to_copel_brl", "fine_brl", "curtailed_kwh",
            "hours_over_105", "v_max_pu", "bill_brl", "battery_change_kwh"]
    out = pd.DataFrame({"duilio": daily_baseline[cols].mean(), "policy": daily_policy[cols].mean()})
    out["change"] = out.policy - out.duilio
    return out


def load_ppo_policy(run_dir, bundle_path, stage=1, reward_fn=None, observation_fn=None):
    """Policy function from a run folder written by students_rl.train (PPO)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import os
    if stage == 1:
        dummy = DummyVecEnv([lambda: DuilioEnv(bundle_path, reward_fn=reward_fn, observation_fn=observation_fn)])
    else:
        from students_rl.shared_env import StreetVecEnv
        dummy = StreetVecEnv(bundle_path, reward_fn=reward_fn, observation_fn=observation_fn)
    norm = VecNormalize.load(os.path.join(run_dir, "vecnormalize.pkl"), dummy)
    norm.training = False
    model = PPO.load(os.path.join(run_dir, "model.zip"), device="cpu")
    from students_rl.per_house import PerHousePolicy, add_house_index
    per_house = isinstance(model.policy, PerHousePolicy)

    def policy(obs):
        o = norm.normalize_obs(np.asarray(obs, dtype=np.float32))
        if per_house:
            o = add_house_index(o, model.policy.n_houses)
        return model.predict(o, deterministic=True)[0]
    return policy
