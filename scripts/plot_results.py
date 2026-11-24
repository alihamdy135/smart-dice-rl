"""Plot periodic training evaluation and final evaluation metrics."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    out = Path("results/plots")
    out.mkdir(parents=True, exist_ok=True)
    curves_path = Path("results/training_curves.csv")
    if curves_path.exists():
        curves = pd.read_csv(curves_path)
        for metric, ylabel, filename in [
            ("success_rate", "Evaluation success rate", "success_rate.png"),
            ("mean_steps", "Mean moves per evaluation episode", "moves.png"),
            ("mean_return", "Mean cumulative evaluation return", "returns.png"),
        ]:
            for size, group in curves.groupby("board_size"):
                ax = group.pivot(index="training_steps", columns="algorithm", values=metric).plot(figsize=(9, 5), marker="o")
                ax.set_title(f"Board size {size}")
                ax.set_xlabel("Training environment steps")
                ax.set_ylabel(ylabel)
                ax.figure.tight_layout()
                ax.figure.savefig(out / f"board_{size}_{filename}", dpi=160)
                plt.close(ax.figure)
    episode_path = Path("results/evaluation_episodes.csv")
    if episode_path.exists():
        episodes = pd.read_csv(episode_path)
        summary = episodes.groupby(["algorithm", "board_size"]).agg(
            success_rate=("success", "mean"), mean_steps=("steps", "mean"),
            mean_return=("return", "mean"), std_steps=("steps", "std")).reset_index()
        summary.to_csv(Path("results/summary.csv"), index=False)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
