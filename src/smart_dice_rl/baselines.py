"""Reference policies and shortest-path solver."""
from collections import deque
import numpy as np

def shortest_path(board_size, transitions):
    """BFS for the minimum number of chosen moves on the deterministic board."""
    q=deque([(1,[])])
    seen={1}
    while q:
        pos,path=q.popleft()
        for roll in range(1,7):
            target=pos+roll
            if target>board_size: continue
            nxt=transitions.get(target,target)
            if nxt==board_size: return path+[roll]
            if nxt not in seen: seen.add(nxt); q.append((nxt,path+[roll]))
    return None

def greedy_shortest_action(position, board_size, transitions):
    path=shortest_path_from(position,board_size,transitions)
    return (path[0]-1) if path else 0

def shortest_path_from(start, board_size, transitions):
    q=deque([(start,[])])
    seen={start}
    while q:
        pos,path=q.popleft()
        for roll in range(1,7):
            target=pos+roll
            if target>board_size: continue
            nxt=transitions.get(target,target)
            if nxt==board_size: return path+[roll]
            if nxt not in seen: seen.add(nxt); q.append((nxt,path+[roll]))
    return None

def random_action(env,rng): return int(rng.integers(env.action_space.n))
