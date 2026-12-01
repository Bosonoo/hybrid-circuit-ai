"""L1: backpropagation through time (the ceiling).

The forward pass uses small Euler steps, whose gradient is simple to write by
hand; at 1 ms it stays within a few hundredths of a percent of the exact
update (see tests/test_m1_continuity.py). Trained circuits are always scored
on the exact update.
"""
from __future__ import annotations

import time

import numpy as np

from model.circuit import G_MAX, K_MAX, dsigmoid, sigmoid


class Prepared:
    """Per-iteration constants derived from the raw parameters."""

    def __init__(self, circ, p):
        self.circ = circ
        self.base = circ.base_conductance(p)
        g = circ.gated
        self.base_g = self.base[g]
        self.a_g = p["a"][g]
        self.b_g = p["b"][g]
        self.C = circ.capacitance(p)
        self.k = circ.input_gain(p)
        self.W, self.D = circ.W, circ.D


def _rate(circ, P, v, u, load):
    """dv/dt and the pieces the backward pass needs, at states v (B, n)."""
    g, gn = circ.gated, circ.gate_nodes
    drop = v @ circ.Mf + circ.bdrop
    sz = sigmoid(P.a_g * v[:, gn] + P.b_g)
    G = np.broadcast_to(P.base, (v.shape[0], circ.topo.E)).copy()
    G[:, g] = P.base_g * sz
    net = -(G * drop) @ circ.Mf.T
    net[:, P.W] += P.k[0] * u[:, 0]
    net[:, P.D] += P.k[1] * u[:, 1]
    if load is not None:
        net[:, load.outs] -= load.current(v[:, load.outs])
    return net / P.C, (drop, sz, G, net)


def forward(circ, p, v0, U, dt, load=None, method="euler"):
    """Forward pass. U: (B, T, 2) command values at step starts. Returns V (B, T+1, n).

    method "euler": v += dt f(v). method "midpoint": explicit midpoint (second order),
    needed for fast oscillating nodes, where Euler's lag on the gates slows the waves.
    load: optional LineLoads; its currents are drawn from the output nodes.
    """
    P = Prepared(circ, p)
    B, T, _ = U.shape
    V = np.empty((B, T + 1, circ.topo.n))
    v = v0.copy()
    V[:, 0] = v
    for t in range(T):
        u = U[:, t]
        k1, _ = _rate(circ, P, v, u, load)
        if method == "midpoint":
            k2, _ = _rate(circ, P, v + 0.5 * dt * k1, u, load)
            v = v + dt * k2
        else:
            v = v + dt * k1
        V[:, t + 1] = v
    return V


def _vjp(circ, P, v, u, cot, acc, load, onehot):
    """Given cot = dLoss/d(dv/dt) at states v, add parameter gradients to acc; return dLoss/dv."""
    g, gn = circ.gated, circ.gate_nodes
    _, (drop, sz, G, net) = _rate(circ, P, v, u, load)
    mu = cot / P.C                       # dL/d(net current)
    acc["C"] -= (mu * net / P.C).sum(0)
    acc["k"][0] += (mu[:, P.W] * u[:, 0]).sum()
    acc["k"][1] += (mu[:, P.D] * u[:, 1]).sum()
    q = -(mu @ circ.Mf)                  # dL/d(link current)
    gG = q * drop                        # dL/dG
    dv = (q * G) @ circ.Mf.T             # through the drops
    gGg = gG[:, g]
    gz = gGg * P.base_g * sz * (1.0 - sz)
    dv += (gz * P.a_g) @ onehot          # through the gates
    acc["a"] += (gz * v[:, gn]).sum(0)
    acc["b"] += gz.sum(0)
    acc["base"][~g] += gG[:, ~g].sum(0)
    acc["base"][g] += (gGg * sz).sum(0)
    if load is not None:
        dv[:, load.outs] -= mu[:, load.outs] * load.slope(v[:, load.outs])
    return dv


def backward(circ, p, V, U, gV, dt, load=None, method="euler"):
    """Gradients of the loss w.r.t. the raw parameters, given dLoss/dV."""
    P = Prepared(circ, p)
    T = V.shape[1] - 1
    n = circ.topo.n
    g = circ.gated
    Eg = g.sum()
    onehot = np.zeros((Eg, n))
    onehot[np.arange(Eg), circ.gate_nodes] = 1.0
    acc = dict(base=np.zeros(circ.topo.E), a=np.zeros(Eg), b=np.zeros(Eg), C=np.zeros(n), k=np.zeros(2))
    lam = gV[:, T].copy()
    for t in range(T - 1, -1, -1):
        v = V[:, t]
        u = U[:, t]
        if method == "midpoint":
            k1, _ = _rate(circ, P, v, u, load)
            dvh = _vjp(circ, P, v + 0.5 * dt * k1, u, dt * lam, acc, load, onehot)
            dv0 = _vjp(circ, P, v, u, 0.5 * dt * dvh, acc, load, onehot)
            lam = lam + dvh + dv0 + gV[:, t]
        else:
            lam = lam + _vjp(circ, P, v, u, dt * lam, acc, load, onehot) + gV[:, t]
    grads = {}
    gw = acc["base"] * G_MAX * dsigmoid(p["w"])
    gw[circ.fixed] = 0.0
    grads["w"] = gw
    full_a = np.zeros_like(p["a"])
    full_b = np.zeros_like(p["b"])
    full_a[g] = acc["a"]
    full_b[g] = acc["b"]
    grads["a"] = full_a
    grads["b"] = full_b
    t = circ.topo
    grads["c"] = acc["C"] * (t.cap_max - t.cap_min) * dsigmoid(p["c"])
    grads["k"] = acc["k"] * K_MAX * dsigmoid(p["k"])
    return grads


class Adam:
    def __init__(self, params, lr=0.03, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_global(grads, max_norm):
    norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
    if norm > max_norm:
        for k in grads:
            grads[k] *= max_norm / norm
    return norm


def train(circ, p, cfg, loss_and_grad, build_batch, iters=500, batch=32, lr=0.03,
          seed=0, log_every=25, clip=5.0, log=print, schedule=None, grad_fn=None, load=None,
          method="euler"):
    """schedule(it) -> loss weights for that iteration (a curriculum), or None.

    grad_fn(p, V, U, gV, dt) -> gradients; defaults to backprop through time.
    load: optional LineLoads on the output nodes (backprop only).
    method: "euler" or "midpoint" for the forward pass and its exact gradient.
    """
    if grad_fn is None:
        grad_fn = lambda q, V, U, gV, dt: backward(circ, q, V, U, gV, dt, load=load, method=method)
    elif load is not None:
        raise NotImplementedError("line loads are only supported with backprop")
    rng = np.random.default_rng(seed)
    opt = Adam(p, lr=lr)
    history = []
    t0 = time.time()
    for it in range(1, iters + 1):
        if schedule is not None:
            cfg.weights = schedule(it)
        opt.lr = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (it - 1) / iters)))   # cosine decay to 10%
        events, scored, U, v0 = build_batch(cfg, circ, batch, rng)
        V = forward(circ, p, v0, U, cfg.dt, load=load, method=method)
        loss, gV, sc = loss_and_grad(cfg, circ, V, scored)
        grads = grad_fn(p, V, U, gV, cfg.dt)
        gnorm = clip_global(grads, clip)
        opt.step(p, grads)
        sc["grad_norm"] = gnorm
        history.append(sc)
        if log_every and (it % log_every == 0 or it == 1):
            recent = history[-log_every:]
            avg = {k: float(np.mean([h[k] for h in recent])) for k in recent[0]}
            log(f"iter {it:5d}  loss {avg['loss']:8.3f}  direction {avg['direction']:.3f}  "
                f"independence {avg['independence']:.3f}  hold drift {avg['hold_drift']:.4f}  "
                f"|g| {avg['grad_norm']:.2f}  {time.time() - t0:6.0f}s")
    return history
