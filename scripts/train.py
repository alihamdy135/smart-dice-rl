"""Train DQN, PPO and A2C on the three course board sizes."""
import argparse
import json
from pathlib import Path

import pandas as pd
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from smart_dice_rl.env import SmartDiceEnv, make_board

ALGOS = {"DQN": DQN, "PPO": PPO, "A2C": A2C}


class PeriodicEvaluation(BaseCallback):
    """Record task metrics at fixed training-step checkpoints."""
    def __init__(self, env_factory, algorithm, board_size, frequency, episodes, seed):
        super().__init__()
        self.env_factory = env_factory
        self.algorithm = algorithm
        self.board_size = board_size
        self.frequency = frequency
        self.episodes = episodes
        self.seed = seed
        self.rows = []

    def _on_step(self):
        if self.n_calls % self.frequency:
            return True
        successes, lengths, returns = [], [], []
        for episode in range(self.episodes):
            env = self.env_factory()
            obs, _ = env.reset(seed=self.seed + episode)
            total = 0.0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total += reward
                if terminated or truncated:
                    break
            successes.append(float(info["success"]))
            lengths.append(env.steps)
            returns.append(total)
            env.close()
        self.rows.append({
            "algorithm": self.algorithm,
            "board_size": self.board_size,
            "training_steps": self.num_timesteps,
            "success_rate": sum(successes) / len(successes),
            "mean_steps": sum(lengths) / len(lengths),
            "mean_return": sum(returns) / len(returns),
        })
        print(f"Eval {self.algorithm} board={self.board_size} steps={self.num_timesteps}: "
              f"success={self.rows[-1]['success_rate']:.3f}, moves={self.rows[-1]['mean_steps']:.2f}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--boards", type=int, nargs="+", default=[30, 50, 100])
    ap.add_argument("--out", default="models")
    ap.add_argument("--eval-freq", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)
    all_curves = []

    for size in args.boards:
        count = {30: (3, 3), 50: (5, 5), 100: (8, 8)}.get(
            size, (max(1, size // 12), max(1, size // 12)))
        board = make_board(size, *count, seed=args.seed)
        (out / f"board_{size}.json").write_text(
            json.dumps({"size": size, "transitions": board}, indent=2))
        check_env(SmartDiceEnv(size, board), warn=True)
        for name, cls in ALGOS.items():
            env = Monitor(SmartDiceEnv(size, board))
            callback = PeriodicEvaluation(
                lambda: SmartDiceEnv(size, board), name, size,
                args.eval_freq, args.eval_episodes, args.seed + 10_000)
            kwargs = {"policy": "MlpPolicy", "env": env, "seed": args.seed,
                      "verbose": 1, "tensorboard_log": "logs/"}
            if name == "DQN":
                kwargs.update(learning_starts=1_000, buffer_size=50_000,
                              batch_size=64, exploration_fraction=0.25)
            else:
                kwargs.update(n_steps=128 if name == "PPO" else 32)
            model = cls(**kwargs)
            model.learn(total_timesteps=args.timesteps, callback=callback,
                        progress_bar=False)
            model.save(out / f"{name.lower()}_board_{size}")
            env.close()
            all_curves.extend(callback.rows)
            pd.DataFrame(all_curves).to_csv(results_dir / "training_curves.csv", index=False)


if __name__ == "__main__":
    main()
