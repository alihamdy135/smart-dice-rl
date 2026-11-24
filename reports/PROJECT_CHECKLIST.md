# Full Project Checklist

## Definition and modeling
- [x] Select Smart Dice game described in attached project handout.
- [x] Define objective, state, actions, transitions, terminal/truncation, overshoot rule, and initial reward scheme.
- [x] Explain controllable-die core task versus random-die extension.
- [ ] Confirm final rules and reward design with course instructor.

## Environment
- [x] Gymnasium-compatible reset/step/render/close implementation.
- [x] Discrete action and normalized observation spaces.
- [x] Seeded board generator and fixed board layout serialization.
- [ ] Run Gymnasium and SB3 environment checkers.
- [ ] Verify edge cases: overshoot, goal, snake/ladder, timeout, seeding.
- [ ] Optional render/animation for presentation.

## Agents
- [x] DQN definition and training script.
- [x] PPO definition and training script.
- [x] A2C definition and training script.
- [x] Explain algorithm rationale in README/report.
- [ ] Optional tabular Q-Learning and SARSA baselines if explicitly required.

## Experimental design
- [x] Define 30, 50, 100-square board configurations.
- [x] Same generated board per size and seed across agents.
- [x] Evaluation metrics and BFS reference.
- [ ] Train multiple independent seeds per algorithm/configuration.
- [ ] Tune a small, predeclared hyperparameter budget fairly.
- [ ] Add random-policy evaluation and report results.
- [ ] Set convergence criterion before interpreting results.

## Results/report
- [x] Report template and question checklist.
- [x] Periodic evaluation checkpoints and CSV/plot scripts for reward, success rate, and moves.
- [ ] Run training and evaluation.
- [ ] Produce reward, success-rate and moves plots.
- [ ] Fill results table with measured values (include variability).
- [ ] Discuss BFS vs RL and limits of the deterministic controllable setup.
- [ ] Capture before/after demonstration.

## Submission/reproducibility
- [x] Setup and run instructions.
- [x] Dependency manifest and gitignore.
- [ ] Confirm clean install in a new virtual environment.
- [ ] Commit board JSON, models only if size/course policy allows, and measured CSV/plots.
- [ ] Add author/course metadata and final citations.
