# Smart Dice Board Game: Learning to Win Using Deep Reinforcement Learning

**Author:** TODO  
**Course:** TODO  
**Date:** TODO

## Abstract
This project studies three deep reinforcement learning algorithms—DQN, PPO, and A2C—on a Gymnasium implementation of a controllable-dice snakes-and-ladders board game. The agent observes its current square and selects a die value from one to six. The experimental plan evaluates three board sizes and compares learned agents with random play and breadth-first search. Insert measured results after running the supplied scripts; this draft intentionally contains no fabricated performance claims.

## Research question and hypotheses
How do DQN, PPO, and A2C differ in win rate, game length, return, and training efficiency as the deterministic board grows? The hypothesis is that DQN may benefit from replay on this small discrete action problem; PPO may provide robust policy optimization; A2C provides a simpler actor-critic reference. These are hypotheses, not results.

## Environment and MDP
A board has N squares, start 1, goal N, six selectable die outcomes, and fixed snake/ladder mappings. The observation is the current position normalized into [0,1]. An action attempts to move forward; overshoot leaves the player in place with -10. Landing transitions apply immediately. The episode terminates at the goal or truncates at a configured move limit. The fixed-board setting is Markov because the current square plus the known fixed transition map determines all possible next states. If board layouts vary but are hidden, the same position alone is not Markov; expose the layout or keep it fixed per policy.

Initial reward: goal +100, ladder +20, snake -20, normal move -1, overshoot -10. Rewards shape behavior and can favor repeated special-square contact or obscure the actual objective. Report success and move counts in addition to return, and test a goal/step-cost-only variant.

## Algorithms and rationale
- **DQN:** estimates action values; replay buffer reuses transitions and target network stabilizes learning. The six actions suit discrete Q-learning.
- **PPO:** actor-critic policy-gradient method with clipped policy updates; a stable policy-based comparison.
- **A2C:** actor-critic method that learns a policy and value function from rollout batches; provides a second policy-based method with a different update style.

All three are implemented via Stable-Baselines3. Tabular Q-Learning and SARSA are not deep RL; include them only as optional classical baselines.

## Experimental setup
| Board | Squares | Snakes | Ladders | Training steps | Seeds |
|---|---:|---:|---:|---:|---|
| Small | 30 | 3 | 3 | TODO | TODO |
| Medium | 50 | 5 | 5 | TODO | TODO |
| Large | 100 | 8 | 8 | TODO | TODO |

Keep board layout, reward function, evaluation episodes, and seed sets consistent across algorithms. Training evaluates every 10,000 environment steps (200 episodes by default); the script writes `training_curves.csv` for reward, success rate, and mean moves. Use these checkpoints for the convergence rule. Report versions, hardware, hyperparameters, and total environment steps. Suggested convergence criterion: first checkpoint with at least 95% success over 200 evaluation episodes, maintained at the next two checkpoints; otherwise state not converged within the budget.

## Metrics and baselines
Win percentage, mean steps, mean cumulative reward, variation across seeds, and training budget to convergence. Compare with random actions and BFS shortest path. BFS is an exact planner for each fully known deterministic board and may be better suited to that setting than RL. RL’s case is stronger for stochastic/dynamic layouts or partial information, but the environment and observation must model those conditions fairly.

## Results
**Pending experiment run.** Populate this section from `results/summary.csv` and plots after training. Do not infer values from training curves alone.

| Board | Algorithm | Win rate | Mean moves | Mean return | Across-seed spread |
|---|---|---:|---:|---:|---:|
| TODO | TODO | TODO | TODO | TODO | TODO |

Figures to include: success rate, moves, and cumulative return versus training progress; final algorithm comparison; optional sample board and learned trajectory.

## Discussion prompts
1. Why is the fixed-board problem an MDP? What extra observation is needed for changing hidden boards?
2. How did reward design affect success and policy behavior?
3. How did exploration affect learning?
4. Why might Q-learning and SARSA differ (off-policy optimal target versus on-policy behavior target)?
5. How did board size/special-square placement affect performance?
6. Did any method converge under the declared rule?
7. How does each policy compare with BFS and random play?
8. In which stochastic/dynamic settings could RL add value over planning?

## Limitations and conclusion
State limitations including selected-die controllability, single-agent dynamics, fixed-board assumptions, finite seed coverage, reward dependence, and BFS’s strong position on deterministic known maps. Write the conclusion only after filling measured results.

## Reproduction
See the root README for installation and commands. Attach `evaluation_episodes.csv`, `summary.csv`, plots, saved board definitions, seeds, package versions, and final notebook execution.
