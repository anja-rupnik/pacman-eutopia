"""Raid safety for our pacman: two rules that restrict the coordinator's choice of move, never add a move of their own.

1. Traps. A cell on the enemy side that alone cuts a region off from our side (a room's only door, a corridor's mouth)
   is a *gate* of every cell in that region. A ghost standing on a gate keeps a pacman inside from ever getting home:
   the strong contest teams park a ghost on the door of a room our raider is eating in and leave it there for the rest
   of the game (officeCapture: 235-249 of our raider's ~300 moves stuck in 8-11 cells, in all 6 losses to PACster).
   A move into a cell is allowed only if, for every gate of that cell, we reach the gate before any enemy that could
   stand on it can (visible enemies from their position, hidden ones from every cell their belief allows).
2. Banking. Carrying at least `bank_carry` food, only moves that bring us closer to home are allowed (jumboCapture:
   our raider carried 26-63 food for 125-255 moves and lost it).

`allowed` returns a mask over world actions; the caller takes the network's best move inside it, or the network's own
move when the mask is empty (already trapped: nothing to gain from overriding). Python 3.8 + numpy.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from pacman_jax import common
from pacman_jax.common import NUM_AGENTS

UNREACHABLE = 10 ** 6


def gates_of(walls: np.ndarray, home: np.ndarray) -> List[Tuple[int, ...]]:
    """For every cell (index x * h + y), the enemy-side cells that each cut it off from our side, outermost first.

    Articulation points of the maze with every home cell joined to one virtual root, by an iterative depth-first
    search from that root: a non-root cell p separates the subtree of its child c from the root iff low[c] >= tin[p].
    """
    w, h = walls.shape
    n = w * h
    open_ = ~walls.reshape(-1)
    home_ = home.reshape(-1) & open_
    root = n
    adj: List[List[int]] = [[] for _ in range(n + 1)]
    for x in range(w):
        for y in range(h):
            i = x * h + y
            if not open_[i]:
                continue
            for dx, dy in ((1, 0), (0, 1)):
                X, Y = x + dx, y + dy
                if X < w and Y < h and open_[X * h + Y]:
                    j = X * h + Y
                    adj[i].append(j)
                    adj[j].append(i)
            if home_[i]:
                adj[root].append(i)
                adj[i].append(root)
    tin = [-1] * (n + 1)
    low = [0] * (n + 1)
    parent = [-1] * (n + 1)
    order: List[int] = []
    timer = 0
    tin[root] = low[root] = timer
    stack = [(root, 0)]
    while stack:
        u, k = stack[-1]
        if k < len(adj[u]):
            stack[-1] = (u, k + 1)
            v = adj[u][k]
            if tin[v] < 0:
                timer += 1
                tin[v] = low[v] = timer
                parent[v] = u
                order.append(v)
                stack.append((v, 0))
            elif v != parent[u]:
                low[u] = min(low[u], tin[v])
        else:
            stack.pop()
            if parent[u] >= 0:
                p = parent[u]
                low[p] = min(low[p], low[u])
    gates: List[Tuple[int, ...]] = [()] * n
    for v in order:  # parents come before their children
        p = parent[v]
        if p == root:
            continue
        inherited = gates[p]
        gates[v] = inherited + (p,) if (low[v] >= tin[p] and not home_[p]) else inherited
    return gates


class RaidSafety:
    def __init__(self, walls: np.ndarray, home: np.ndarray, dist: np.ndarray, to_home: np.ndarray,
                 bank_carry: int, trap_margin: int = 0, trap: bool = True, trap_hidden: bool = True) -> None:
        self.walls, self.home, self.dist, self.to_home = walls, home, dist, to_home
        self.h = walls.shape[1]
        self.gates = gates_of(walls, home) if trap else [()] * walls.size
        self.bank_carry, self.trap_margin, self.trap = bank_carry, trap_margin, trap
        self.trap_hidden = trap_hidden  # False: only enemies we see can seal a gate

    def enemy_reach(self, gate: int, enemy_cells: List[np.ndarray]) -> int:
        """Fewest moves any (unscared) enemy needs to stand on `gate`."""
        best = UNREACHABLE
        for cells in enemy_cells:
            if len(cells):
                best = min(best, int(self.dist[cells, gate].min()))
        return best

    def allowed(self, game_state: Any, agent: int, pos: np.ndarray, enemies: Tuple[int, ...],
                belief: np.ndarray) -> Optional[np.ndarray]:
        """Mask over world actions (len 5) for `agent`, or None when no rule applies (not a pacman, or nothing
        restricted)."""
        me = game_state.get_agent_state(agent)
        here = pos[agent]
        legal = common.legal_world_actions(np, self.walls, here)
        targets = [here + common.ACTION_VECTORS[a] for a in range(len(legal))]
        mask = legal.copy()
        restricted = False
        carrying = int(me.num_carrying)
        if self.bank_carry and me.is_pacman and carrying >= self.bank_carry:
            now = self.to_home[tuple(here)]
            closer = np.array([legal[a] and self.to_home[tuple(targets[a])] < now for a in range(len(legal))])
            if closer.any():
                mask &= closer
                restricted = True
        if self.trap:
            enemy_cells = []
            for slot, e in enumerate(enemies):
                state = game_state.get_agent_state(e)
                if game_state.get_agent_position(e) is not None:
                    cells = np.array([pos[e][0] * self.h + pos[e][1]])
                elif self.trap_hidden:
                    cells = np.flatnonzero(belief[slot].reshape(-1) > 1e-3)
                else:
                    continue
                enemy_cells.append((cells, int(state.scared_timer)))
            safe = np.ones(len(legal), dtype=bool)
            for a in range(len(legal)):
                if not legal[a]:
                    continue
                t = targets[a]
                cell = int(t[0]) * self.h + int(t[1])
                if self.home[tuple(t)]:
                    continue
                for g in self.gates[cell]:
                    ours = int(self.dist[cell, g])
                    # a scared enemy can't stop us while it stays scared through our escape
                    threats = [cells for cells, scared in enemy_cells if scared <= 2 * ours + 2]
                    if self.enemy_reach(g, threats) <= ours + self.trap_margin:
                        safe[a] = False
                        break
            if (mask & safe).any() and not safe[legal].all():
                mask &= safe
                restricted = True
        return mask if restricted else None
