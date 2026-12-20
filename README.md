# Smart Dice Board Game: Learning to Win with Deep Reinforcement Learning

Course project implementing the attached Smart Dice board as a Gymnasium environment and comparing **DQN, PPO, and A2C** using Stable-Baselines3. It includes deterministic boards, seeded generation, BFS/random baselines, evaluation scripts, a report template, and a notebook.

## Full course notebook (recommended)

Run [`notebooks/smart_dice_rl.ipynb`](notebooks/smart_dice_rl.ipynb) from top to bottom in Kaggle or Jupyter. This self-contained notebook implements **Q-Learning, SARSA, DQN, PPO and A2C**, random and BFS references, 30/50/100-square boards, three seeds, episode-based learning curves and sustained convergence, held-out layouts, dynamic DQN, reward ablation, and stochastic dice with a one-use avoidance action. The full profile uses a cooperative 105-minute budget with per-run caps and saves a completion manifest, CSVs, figures, checkpoints, report and ZIP. CPU is recommended even with a T4 accelerator. Time-capped runs are marked as incomplete; no full measured results are committed yet. Use `QUICK=True` only for a smoke test. The older standalone command-line scripts below remain a three-deep-agent demonstration and are not the full assignment workflow.

## Project status

This repository contains the complete experiment workflow. No trained results are claimed until you run the training and evaluation commands below; generated model files and CSV/plot outputs are intentionally not committed.

## Setup

Python 3.10+ is required. From the project root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
````

## Run

```bash
python scripts/train.py --timesteps 100000 --seed 7
python scripts/evaluate.py --episodes 500 --seed 1000
python scripts/plot_results.py
jupyter notebook notebooks/smart_dice_rl.ipynb
```

Training all algorithms on all three boards can take time. Start with `--boards 30 --timesteps 20000 --eval-episodes 25`, then run the full experiment. TensorBoard logs are written to `logs/`.

## MDP and rules

- State: player position, encoded as one normalized scalar. The board is fixed within an experiment, so it need not be part of the observation.
- Action: `Discrete(6)`, where actions 0..5 mean choosing die values 1..6.
- Transition: move by the chosen value; apply a snake or ladder on the landing square immediately.
- Overshoot: position stays unchanged and receives -10.
- Rewards: goal +100, ladder +20, snake -20, normal move -1, overshoot -10. A win overrides other rewards.
- End: goal is `terminated`; max-steps cutoff is `truncated`.

Reward magnitudes follow the attached handout as a starting point, not as a guarantee of good learning. Compare against a simpler goal-plus-step-cost reward as an ablation to detect reward-induced behavior.

## Algorithms

- **DQN:** off-policy value learning with replay buffer and target network; sample-efficient for small discrete action spaces.
- **PPO:** on-policy actor-critic with clipped policy updates; robust, broadly applicable comparison.
- **A2C:** synchronous actor-critic using rollout advantages; simpler update scheme and useful speed/stability contrast.

All use identical board layouts and evaluation seeds. DQN, PPO, and A2C are DRL algorithms. The handout also mentions tabular Q-Learning and SARSA; both are required for the handout's comparison and are implemented in the full course notebook.

## Experiments and evaluation

Default boards: 30 squares (3 snakes/3 ladders), 50 (5/5), 100 (8/8). Each training board is generated with the same seed across algorithms. The evaluation script reports win rate, mean moves, mean return and standard deviation of moves. `baselines.shortest_path` computes the BFS minimum move count for each fixed deterministic board. Add multiple independent training seeds before drawing conclusions.

Convergence is not assumed by these scripts. For the report, define it in advance (suggestion: first evaluation checkpoint with >=95% win rate over 200 episodes, maintained at the next two checkpoints). If that threshold is not reached, report “not converged within budget.”

## Data and source notes

The Sudoku and Rubik's Cube Kaggle datasets supplied in the project prompt are not inputs to this board-game experiment. They are puzzle/solution data, not Gymnasium environments. Sudoku and Angry Birds would need different observations, actions, and reward designs.

## Reproducibility

Record Python/package versions, OS, hardware, training steps, seed, board transition JSON, evaluation count, and any changed hyperparameters in `reports/REPORT.md`. Keep the generated `models/` and `results/` when submitting your final measured results. Training evaluates the current policy every 10,000 steps on 200 episodes by default and writes `results/training_curves.csv`; `scripts/plot_results.py` creates learning curves from these checkpoints and a final metrics table from the separate evaluation run.
