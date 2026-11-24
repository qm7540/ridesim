"""Train a shared-policy DQN for idle-driver repositioning on one scenario.

    python experiments/train_dqn.py --scenario hotspot --episodes 500 --seed 42
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

from ridesim.agent import DQNAgent
from ridesim.rl_env import RideShareEnv
from ridesim.scenarios import SCENARIOS, make_demand

GRID_SIZE = 20
NUM_DRIVERS = 15
MAX_STEPS = 500


def make_env(scenario, grid_size=GRID_SIZE, max_steps=MAX_STEPS):
    return RideShareEnv(num_drivers=NUM_DRIVERS, grid_size=grid_size, max_steps=max_steps,
                        demand_generator=make_demand(scenario, grid_size, max_steps))


def train(scenario, num_episodes, seed, output_dir):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = make_env(scenario)
    agent = DQNAgent(
        obs_dim=env.obs_dim,
        n_actions=5,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=int(num_episodes * MAX_STEPS * 0.5),  # explore for roughly the first half of training
        batch_size=128,
        target_update_freq=500,
        buffer_size=100_000,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"train_{scenario}_s{seed}.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(["episode", "reward", "epsilon", "loss", "idle_driver_steps"])

    all_rewards = []
    for ep in range(num_episodes):
        obs_dict, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        losses = []
        idle_driver_steps = 0  # (driver, step) pairs the policy acted on this episode
        done = False

        while not done:
            if not obs_dict:
                # every driver is busy, just advance the sim
                obs_dict, reward, done, _, _ = env.step({})
                total_reward += reward
                continue

            actions = {did: agent.select_action(obs, training=True) for did, obs in obs_dict.items()}
            idle_driver_steps += len(actions)

            prev_obs_dict = obs_dict
            obs_dict, reward, done, _, _ = env.step(actions)
            total_reward += reward

            # Store one randomly chosen driver's transition per step. Storing all of them
            # floods the buffer with near-identical samples sharing the same global reward.
            sampled_id = random.choice(list(prev_obs_dict))
            # if that driver got assigned a rider it has no next idle obs, so use zeros
            next_obs = obs_dict.get(sampled_id, np.zeros(env.obs_dim, dtype=np.float32))
            agent.store(prev_obs_dict[sampled_id], actions[sampled_id], reward, next_obs, float(done))

            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

        avg_loss = float(np.mean(losses)) if losses else 0.0
        all_rewards.append(total_reward)
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([ep, f"{total_reward:.2f}", f"{agent.epsilon:.4f}",
                                    f"{avg_loss:.6f}", idle_driver_steps])

        if ep % 10 == 0:
            recent = np.mean(all_rewards[-10:])
            print(f"[{scenario}] ep {ep}/{num_episodes}  reward={total_reward:.1f}  "
                  f"avg10={recent:.1f}  eps={agent.epsilon:.3f}")

    model_path = output_dir / f"dqn_{scenario}_s{seed}.pt"
    agent.save(model_path)
    print(f"saved model to {model_path}")
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="uniform", choices=SCENARIOS)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    train(args.scenario, args.episodes, args.seed, args.output_dir)
