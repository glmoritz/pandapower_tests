"""
Train an agent with the reward and observation in the ``student/`` folder.

    python -m students_rl.train --stage 1 --steps 1000000 --envs 16 --name my_first_run
    python -m students_rl.train --stage 2 --steps 2000000 --name everyone_learns
    python -m students_rl.train --stage 1 --algo student --name my_own_algorithm

Everything goes to runs/<name>/:
    progress.csv                    evaluation on held-out days during training
    model.zip, vecnormalize.pkl     PPO: the best checkpoint (model_last.zip: the last one)
    eval_daily.csv                  final evaluation, one row per day (and house)
    summary.txt                     final comparison with the duilio policy

--algo student calls ``train(make_env, total_steps, out_dir)`` from
student/agent.py, so you can run your own algorithm on LABIC the same way.
--student <folder> uses another folder instead of student/ (one per student).
"""
import argparse
import copy
import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from students_rl.evaluate import compare, evaluate_stage1, evaluate_stage2  # noqa: E402

DEFAULT_BUNDLE = os.path.join(ROOT, "scenarios", "street_12")


def student_functions(pkg="student"):
    reward = importlib.import_module(f"{pkg}.reward").reward
    try:
        observation = importlib.import_module(f"{pkg}.observation").observation
    except ModuleNotFoundError:
        observation = None
    return reward, observation


def make_env_fn(bundle, stage, reward, observation, episode_days=1):
    """Returns a function that builds one training environment."""
    def make():
        if stage == 1:
            from students_rl.env import DuilioEnv
            return DuilioEnv(bundle, reward_fn=reward, observation_fn=observation, episode_days=episode_days)
        from students_rl.shared_env import MultiHouseEnv
        return MultiHouseEnv(bundle, reward_fn=reward, observation_fn=observation, episode_days=episode_days)
    return make


_BASELINE = {}


def evaluate(bundle, stage, policy, reward, observation):
    run = (lambda pol: evaluate_stage1(bundle, pol, reward_fn=reward, observation_fn=observation)[0]) if stage == 1 \
        else (lambda pol: evaluate_stage2(bundle, pol, reward_fn=reward, observation_fn=observation))
    key = (bundle, stage)
    if key not in _BASELINE:            # the duilio policy does not change during training
        _BASELINE[key] = run(None)
    return run(policy), _BASELINE[key]


def train_sb3(args, out, reward, observation):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    if args.stage == 1:
        venv = make_vec_env(make_env_fn(args.bundle, 1, reward, observation, args.episode_days), n_envs=args.envs,
                            vec_env_cls=SubprocVecEnv if args.envs > 1 else None)
    else:
        from students_rl.shared_env import make_street_vec_env
        venv = make_street_vec_env(args.bundle, n_streets=args.envs, reward_fn=reward,
                                   observation_fn=observation, seed=args.seed, episode_days=args.episode_days)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=args.gamma)
    per_house = args.stage == 2 and args.policy_per_house
    if per_house:
        from students_rl.per_house import HouseIndexWrapper, PerHousePolicy, add_house_index
        n_houses = venv.venv.n_houses
        model = PPO(PerHousePolicy, HouseIndexWrapper(venv, n_houses), n_steps=96 * 2, batch_size=512,
                    gamma=args.gamma, learning_rate=args.lr, seed=args.seed, verbose=0,
                    policy_kwargs=dict(n_houses=n_houses))
    else:
        model = PPO("MlpPolicy", venv, n_steps=96 * 2, batch_size=512, gamma=args.gamma,
                    learning_rate=args.lr, seed=args.seed, verbose=0)

    def policy(obs):
        o = venv.normalize_obs(np.asarray(obs, dtype=np.float32))
        if per_house:
            o = add_house_index(o, n_houses)
        return model.predict(o, deterministic=True)[0]

    progress = []
    best = None   # (score, policy weights, observation statistics, steps)
    chunk = max(args.steps // args.evals, 1)
    t0 = time.time()
    done_steps = 0
    while done_steps < args.steps:
        model.learn(chunk, reset_num_timesteps=False)
        done_steps += chunk
        venv.training = False
        daily, base = evaluate(args.bundle, args.stage, policy, reward, observation)
        venv.training = True
        c = compare(daily, base)
        row = dict(steps=done_steps, minutes=(time.time() - t0) / 60, **{f"{k}_policy": v for k, v in c.policy.items()},
                   **{f"{k}_duilio": v for k, v in c.duilio.items()})
        progress.append(row)
        pd.DataFrame(progress).to_csv(os.path.join(out, "progress.csv"), index=False)
        print(f"[{done_steps:>9} steps, {row['minutes']:.1f} min] total cost R$/day: "
              f"policy {c.policy.total_cost_brl:.2f} vs duilio {c.duilio.total_cost_brl:.2f} | "
              f"fine {c.policy.fine_brl:.2f} vs {c.duilio.fine_brl:.2f} | curtailed kWh/day "
              f"{c.policy.curtailed_kwh:.1f} vs {c.duilio.curtailed_kwh:.1f} | h>1.05 "
              f"{c.policy.hours_over_105:.2f} vs {c.duilio.hours_over_105:.2f}", flush=True)
        model.save(os.path.join(out, "model_last.zip"))
        venv.save(os.path.join(out, "vecnormalize_last.pkl"))
        # keep the best evaluation so far: training (stage 2 above all) can get worse again
        score = c.policy.total_cost_brl     # lower is better
        if best is None or score < best[0]:
            best = (score, copy.deepcopy(model.policy.state_dict()), copy.deepcopy(venv.obs_rms), done_steps)
            model.save(os.path.join(out, "model.zip"))
            venv.save(os.path.join(out, "vecnormalize.pkl"))
    # the final evaluation and model.zip use the best checkpoint
    model.policy.load_state_dict(best[1])
    venv.obs_rms = best[2]
    print(f"best checkpoint: {best[3]} steps ({best[0]:.2f} R$/day); last one in model_last.zip", flush=True)
    venv.close()          # stops the street processes (stage 2); normalize_obs still works
    return policy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--algo", choices=["ppo", "student"], default="ppo")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8, help="parallel environments: houses (stage 1) or streets (stage 2), one process each")
    ap.add_argument("--evals", type=int, default=10, help="evaluations during training")
    ap.add_argument("--episode-days", type=int, default=1,
                    help="days per training episode (the battery carries over between days)")
    ap.add_argument("--policy-per-house", action="store_true",
                    help="stage 2: every house trains its own network instead of sharing one")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ap.add_argument("--name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--student", default="student",
                    help="folder with reward.py / observation.py / agent.py (default: student)")
    args = ap.parse_args()

    out = os.path.join(ROOT, "runs", args.name)
    os.makedirs(out, exist_ok=True)
    reward, observation = student_functions(args.student)
    print(f"stage {args.stage}, algo {args.algo}, {args.steps} steps -> {out}", flush=True)

    if args.algo == "ppo":
        policy = train_sb3(args, out, reward, observation)
    else:
        agent = importlib.import_module(f"{args.student}.agent")
        policy = agent.train(make_env_fn(args.bundle, args.stage, reward, observation, args.episode_days),
                             args.steps, out,
                             n_envs=args.envs)

    daily, base = evaluate(args.bundle, args.stage, policy, reward, observation)
    daily.assign(policy="trained").to_csv(os.path.join(out, "eval_daily.csv"), index=False)
    base.assign(policy="duilio").to_csv(os.path.join(out, "eval_daily_duilio.csv"), index=False)
    summary = compare(daily, base).round(3).to_string()
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
