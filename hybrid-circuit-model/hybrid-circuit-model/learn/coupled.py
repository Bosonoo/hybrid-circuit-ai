"""Coupled learning: a local rule for a circuit at steady state.

The circuit settles twice: once free, and once with its outputs nudged a
little toward their targets. Each conductance then changes by the difference
between its squared voltage drop in the two states. A link needs only its own
two drops, so a physical circuit could run this rule on itself. This is the
rule Penn's self-learning resistor networks use (Stern et al., 2021).
"""
from __future__ import annotations

import numpy as np

from model.circuit import G_MAX


def steady_state(circ, G, clamp_nodes=(), clamp_values=()):
    """Node voltages with no commands, for link conductances G (E,).

    Nodes in clamp_nodes are held at clamp_values; the rest settle.
    """
    n = circ.topo.n
    MG = circ.Mf * G                       # (n, E)
    L = MG @ circ.Mf.T                     # (n, n)
    rhs = -MG @ circ.bdrop                 # (n,)
    clamp_nodes = list(clamp_nodes)
    free = np.array([i for i in range(n) if i not in clamp_nodes])
    v = np.zeros(n)
    if clamp_nodes:
        v[clamp_nodes] = clamp_values
        rhs = rhs - L[:, clamp_nodes] @ np.asarray(clamp_values)
    v[free] = np.linalg.solve(L[np.ix_(free, free)], rhs[free])
    return v


def link_drops(circ, v):
    return v @ circ.Mf + circ.bdrop


def coupled_learning(circ, G0, learnable, out_nodes, targets, eta=0.1, alpha=0.05,
                     steps=5000, g_min=1e-4, tol=None, score=None, log_every=0):
    """Train conductances G toward output voltages `targets` at `out_nodes`.

    Returns the trained G and a history of (step, score) pairs.
    """
    G = G0.copy()
    targets = np.asarray(targets, dtype=float)
    history = []
    for step in range(steps + 1):
        vF = steady_state(circ, G)
        s = score(vF) if score else float(np.abs(vF[out_nodes] - targets).max())
        if log_every and step % log_every == 0:
            history.append((step, s))
        if tol is not None and s <= tol:
            history.append((step, s))
            break
        vC_out = vF[out_nodes] + eta * (targets - vF[out_nodes])
        vC = steady_state(circ, G, out_nodes, vC_out)
        dF = link_drops(circ, vF)
        dC = link_drops(circ, vC)
        G[learnable] += (alpha / eta) * (dF[learnable] ** 2 - dC[learnable] ** 2)
        np.clip(G, g_min, G_MAX, out=G)
    return G, history
