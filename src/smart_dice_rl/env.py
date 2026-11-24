"""Gymnasium environment for the controllable Smart Dice Board Game."""
from __future__ import annotations
from typing import Mapping
import gymnasium as gym
from gymnasium import spaces
import numpy as np


def make_board(size: int, n_snakes: int, n_ladders: int, seed: int = 0) -> dict[int, int]:
    """Create reproducible, non-overlapping snake/ladder transitions."""
    if size < 12 or n_snakes < 0 or n_ladders < 0:
        raise ValueError("size must be >=12 and counts must be non-negative")
    rng = np.random.default_rng(seed)
    starts = np.arange(2, size)
    rng.shuffle(starts)
    board: dict[int, int] = {}
    for start in starts:
        if start in board or start in board.values():
            continue
        if len([1 for a,b in board.items() if b>a]) < n_ladders:
            candidates = np.arange(start + 2, size + 1)
            candidates = [int(x) for x in candidates if x not in board and x not in board.values()]
            if candidates and rng.random() < 0.5:
                board[int(start)] = int(rng.choice(candidates))
        if sum(1 for a,b in board.items() if b<a) < n_snakes:
            candidates = [int(x) for x in range(1, int(start)-1) if x not in board and x not in board.values()]
            if candidates and rng.random() < 0.5:
                board[int(start)] = int(rng.choice(candidates))
        if sum(1 for a,b in board.items() if b>a) >= n_ladders and sum(1 for a,b in board.items() if b<a) >= n_snakes:
            break
    # Fill any missing special transitions deterministically from remaining slots.
    for direction, needed in ((1, n_ladders), (-1, n_snakes)):
        while sum(1 for a,b in board.items() if (b-a)*direction > 0) < needed:
            available = [x for x in range(2, size) if x not in board and x not in board.values()]
            if not available: break
            a = int(rng.choice(available))
            dests = [x for x in (range(a+2,size+1) if direction==1 else range(1,a-1)) if x not in board and x not in board.values()]
            if not dests: continue
            board[a] = int(rng.choice(list(dests)))
    if sum(1 for a,b in board.items() if b>a) != n_ladders or sum(1 for a,b in board.items() if b<a) != n_snakes:
        raise ValueError("Could not construct requested board; reduce special squares or increase size")
    return board


class SmartDiceEnv(gym.Env):
    """Agent chooses the die value; landing snakes/ladders apply immediately.

    Actions are 0..5, corresponding to die results 1..6. Overshoots leave the
    player in place and receive invalid_penalty. A move is truncated at max_steps.
    Observation is current position normalized to [0,1]. Board is fixed per episode
    family; randomized boards require exposing board layout in observation.
    """
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, size: int = 30, transitions: Mapping[int,int] | None = None,
                 n_snakes: int = 3, n_ladders: int = 3, max_steps: int | None = None,
                 reward_goal: float = 100.0, reward_ladder: float = 20.0,
                 reward_snake: float = -20.0, reward_step: float = -1.0,
                 invalid_penalty: float = -10.0, render_mode: str | None = None):
        super().__init__()
        if size < 2: raise ValueError("size must be at least 2")
        self.size = int(size)
        self.transitions = dict(transitions) if transitions is not None else make_board(size,n_snakes,n_ladders)
        for a,b in self.transitions.items():
            if not (1 < int(a) < size and 1 <= int(b) <= size and int(a) != int(b)):
                raise ValueError(f"Invalid transition {a}->{b}")
        self.max_steps = max_steps or size * 4
        self.rewards = (reward_goal,reward_ladder,reward_snake,reward_step,invalid_penalty)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self.position = 1
        self.steps = 0

    def _obs(self): return np.array([(self.position-1)/(self.size-1)], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position, self.steps = 1, 0
        return self._obs(), {"position": self.position}

    def step(self, action):
        if not self.action_space.contains(action): raise ValueError(f"Action must be in 0..5, got {action}")
        roll = int(action) + 1
        self.steps += 1
        target = self.position + roll
        if target > self.size:
            reward, landed, event = self.rewards[4], self.position, "overshoot"
        else:
            landed = target
            event = "normal"
            if landed in self.transitions:
                old = landed; landed = int(self.transitions[old])
                event = "ladder" if landed > old else "snake"
            self.position = landed
            reward = self.rewards[1] if event == "ladder" else self.rewards[2] if event == "snake" else self.rewards[3]
        won = self.position == self.size
        if won: reward = self.rewards[0]
        terminated = bool(won)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        info = {"position": self.position, "roll": roll, "event": event, "success": won}
        if self.render_mode == "human": print(self.render())
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        special = ", ".join(f"{a}->{b}" for a,b in sorted(self.transitions.items())) or "none"
        return f"Square {self.position}/{self.size} | turns {self.steps} | transitions: {special}"

    def close(self): pass
