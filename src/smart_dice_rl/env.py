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
    board: dict[int, int] = {}
    used_squares: set[int] = set()
    for direction, needed in ((1, n_ladders), (-1, n_snakes)):
        if needed == 0:
            continue
        pairs = [
            (start, destination)
            for start in range(2, size)
            for destination in (range(start + 1, size + 1) if direction == 1 else range(1, start))
        ]
        rng.shuffle(pairs)
        added = 0
        for start, destination in pairs:
            if start in used_squares or destination in used_squares:
                continue
            board[int(start)] = int(destination)
            used_squares.update((int(start), int(destination)))
            added += 1
            if added == needed:
                break
        if added != needed:
            raise ValueError("Could not construct requested board; reduce special squares or increase size")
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
