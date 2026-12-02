"""A faster exact step that uses the circuit's structure.

exact_step (model/update.py) solves the whole circuit as one matrix every
step. Most links in these circuits run from a node to the source or to ground,
with other nodes acting only as gates. A gate draws no current, so with the
gates held for one step such a node is not coupled to any other node, and its
exact solution over the step is a single exponential:

    v(t + dt) = exp(-g dt / C) v + dt * phi(-g dt / C) * r / C

where g is the node's total conductance and r the current pushed into it.
Only nodes joined by a node-to-node link are coupled. They form small blocks
(in W1, one block of three: D, M1, M2).

block_step solves each lone node with that formula and each block with the
modal formula exact_step uses, restricted to the block. The conductance matrix
is block-diagonal, so this is the same solution, not an approximation: the two
agree to rounding error (tests/test_block_update.py). The gates are re-read at
the step's midpoint exactly as in exact_step. Only numpy is needed.

    from model.block_update import block_step, block_simulate
    v = block_step(circ, p, v, u_mid, dt)        # drop-in for exact_step

The cost per step grows with the number of links. Where the structure cannot
help, block_step hands the step to exact_step: when plain links join every node
into one block, and for circuits of SMALL nodes or fewer, where the full matrix
is as quick (measured: equal at about 20 nodes, W1's 14 nodes about 13% quicker
on the full matrix). Pass always=True to use the block path regardless, as the
tests do.
"""
from __future__ import annotations

import numpy as np

from .update import _phi, exact_step

SMALL = 16      # at or below this many nodes the full matrix step is as quick


class BlockSolver:
    """The circuit's block structure, worked out once per Circuit."""

    def __init__(self, circ):
        topo = circ.topo
        n = topo.n
        edges = np.asarray(topo.edges, dtype=int)
        self.n = n
        node_to_node = (edges < n).all(axis=1)

        if (edges[:, 0] == edges[:, 1]).any():
            # a link from a node to itself is not something this solver models:
            # treat the whole circuit as one block, which is what exact_step does
            members = {0: list(range(n))}
        else:
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for i, j in edges[node_to_node]:
                ri, rj = find(int(i)), find(int(j))
                if ri != rj:
                    parent[ri] = rj
            members = {}
            for i in range(n):
                members.setdefault(find(i), []).append(i)

        blocks = [np.array(m, dtype=int) for m in members.values() if len(m) > 1]
        lone = np.array(sorted(m[0] for m in members.values() if len(m) == 1), dtype=int)

        # ---- lone nodes: every link they have goes to a rail ----
        is_lone = np.zeros(n + 2, dtype=bool)
        is_lone[lone] = True
        node, edge, rail_v = [], [], []
        for col in (0, 1):
            hit = np.nonzero(is_lone[edges[:, col]])[0]
            node.append(edges[hit, col])
            edge.append(hit)
            rail_v.append(circ.vb[edges[hit, 1 - col] - n])
        node = np.concatenate(node)
        order = np.argsort(node, kind="stable")
        self.lone_edge = np.concatenate(edge)[order]
        self.lone_rail_v = np.concatenate(rail_v)[order]
        counts = np.bincount(node, minlength=n)[lone]
        self.lone = lone[counts > 0]
        self.lone_starts = np.concatenate([[0], np.cumsum(counts[counts > 0])[:-1]]).astype(int)
        self.bare = lone[counts == 0]                       # nodes with no links at all

        # ---- blocks, grouped by size so each group is one stacked calculation ----
        by_size = {}
        for blk in blocks:
            by_size.setdefault(len(blk), []).append(blk)
        self.groups = []
        for m, blks in sorted(by_size.items()):
            touching = [np.nonzero(np.isin(edges, blk).any(axis=1))[0] for blk in blks]
            width = max(len(t) for t in touching)
            eidx = np.zeros((len(blks), width), dtype=int)
            Mf = np.zeros((len(blks), m, width))            # padded columns stay zero
            bdrop = np.zeros((len(blks), width))
            for k, (blk, te) in enumerate(zip(blks, touching)):
                eidx[k, :len(te)] = te
                Mf[k, :, :len(te)] = circ.Mf[np.ix_(blk, te)]
                bdrop[k, :len(te)] = circ.bdrop[te]
            self.groups.append((np.array(blks), eidx, Mf, np.swapaxes(Mf, 1, 2).copy(), bdrop))

        self.block_sizes = sorted((len(b) for b in blocks), reverse=True)
        # no structure to use: let exact_step do the step (see block_step)
        self.use_full = n <= SMALL or (bool(self.block_sizes) and self.block_sizes[0] == n)

    def describe(self):
        return (f"{self.n} nodes: {len(self.lone) + len(self.bare)} solved alone, "
                f"{len(self.block_sizes)} coupled blocks"
                + (f" (largest {self.block_sizes[0]})" if self.block_sizes else ""))

    def one_pass(self, circ, p, v_gates, v, I, C, dt):
        """Exact solution over dt from v, with the gates frozen at v_gates."""
        G = circ.conductances(p, v_gates)                   # (B, E)
        out = np.empty_like(v)
        if self.lone.size:
            g = G[:, self.lone_edge]
            total = np.add.reduceat(g, self.lone_starts, axis=1)
            r = np.add.reduceat(g * self.lone_rail_v, self.lone_starts, axis=1) + I[:, self.lone]
            c = C[self.lone]
            z = -(total / c) * dt
            out[:, self.lone] = np.exp(z) * v[:, self.lone] + dt * _phi(z) * r / c
        if self.bare.size:
            out[:, self.bare] = v[:, self.bare] + dt * I[:, self.bare] / C[self.bare]
        for nodes, eidx, Mf, MfT, bdrop in self.groups:
            g = G[:, eidx]                                  # (B, K, width)
            L = (Mf * g[:, :, None, :]) @ MfT               # (B, K, m, m)
            r = -((g * bdrop)[:, :, None, :] @ MfT)[:, :, 0, :] + I[:, nodes]
            s = 1.0 / np.sqrt(C[nodes])                     # (K, m)
            lam, Q = np.linalg.eigh(L * s[:, :, None] * s[:, None, :])
            lam = np.maximum(lam, 0.0)
            QT = np.swapaxes(Q, -1, -2)
            y = (QT @ (v[:, nodes] / s)[..., None])[..., 0]
            f = (QT @ (r * s)[..., None])[..., 0]
            y = np.exp(-lam * dt) * y + dt * _phi(-lam * dt) * f
            out[:, nodes] = (Q @ y[..., None])[..., 0] * s
        return out


def solver_for(circ):
    """The BlockSolver for a circuit, built on first use and kept on the Circuit."""
    solver = getattr(circ, "_block_solver", None)
    if solver is None:
        solver = circ._block_solver = BlockSolver(circ)
    return solver


def block_step(circ, p, v, u_mid, dt, midpoint_gates=True, always=False):
    """One exact step: the same result as exact_step, computed block by block.

    Small circuits and single-block circuits go to exact_step, which is as
    quick there; always=True uses the block path whatever the circuit.
    """
    solver = solver_for(circ)
    if solver.use_full and not always:
        return exact_step(circ, p, v, u_mid, dt, midpoint_gates)
    v = np.asarray(v, dtype=float)
    I = circ.injected(p, u_mid)
    C = circ.capacitance(p)
    v1 = solver.one_pass(circ, p, v, v, I, C, dt)
    if midpoint_gates:
        v1 = solver.one_pass(circ, p, 0.5 * (v + v1), v, I, C, dt)
    return v1


def block_simulate(circ, p, v0, streams, duration, dt, midpoint_gates=True, always=False):
    """Run the circuit on block_step. Same arguments and return as simulate(..., method="exact")."""
    steps = int(round(duration / dt))
    v = np.array(v0, dtype=float)
    out = np.empty((v.shape[0], steps + 1, v.shape[1]))
    out[:, 0] = v
    for s in range(steps):
        v = block_step(circ, p, v, streams(s * dt + 0.5 * dt), dt, midpoint_gates, always)
        out[:, s + 1] = v
    return np.arange(steps + 1) * dt, out
