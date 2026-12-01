"""L2: a local learning rule (e-prop style), for comparison with backprop.

Every parameter keeps an eligibility trace at each node it touches: a slowly
fading record of how it has been pushing that node, which fades at the node's
own relaxation rate. This is the kind of small charge a physical link could
hold. A learning signal at each node says how the loss would change if that
node's voltage changed. A parameter's update is its trace times the learning
signal at its nodes, summed over time. Nothing is sent backward in time.

Two ways to get the learning signal to nodes other than the outputs:

* "random":  output errors reach every node through fixed random feedback
             weights (feedback alignment).
* "local":   output errors spread backward through the circuit's own links
             for a few hops: through each conductance in proportion to its
             share of the neighbour's total conductance, and through each gate
             in proportion to that gate's own sensitivity. Every quantity used
             is available at the link itself.
"""
from __future__ import annotations

import numpy as np

from model.circuit import G_MAX, K_MAX, dsigmoid, sigmoid


class EProp:
    def __init__(self, circ, variant="local", hops=3, seed=0, feedback_scale=1.0):
        self.circ = circ
        self.variant = variant
        self.hops = hops
        t = circ.topo
        n, E = t.n, t.E
        self.e0, self.e1 = t.edges[:, 0], t.edges[:, 1]
        self.free0 = self.e0 < n
        self.free1 = self.e1 < n
        # one-hot maps from edges to their free endpoint nodes (boundary rows are zero)
        self.O0 = np.zeros((E, n))
        self.O1 = np.zeros((E, n))
        self.O0[np.where(self.free0)[0], self.e0[self.free0]] = 1.0
        self.O1[np.where(self.free1)[0], self.e1[self.free1]] = 1.0
        self.absMf = np.abs(circ.Mf)
        g = circ.gated
        self.g = g
        self.gn = circ.gate_nodes
        self.Og = np.zeros((g.sum(), n))
        self.Og[np.arange(g.sum()), self.gn] = 1.0
        r = t.roles
        self.outs = [r["OUT1"], r["OUT2"], r["OFF"]]
        rng = np.random.default_rng(seed + 77)
        self.B = rng.normal(0.0, feedback_scale, (2, n))
        self.B[:, r["OUT1"]] = 0.0
        self.B[:, r["OUT2"]] = 0.0

    def learning_signal(self, e, G, drop, sz, z, p, base_g):
        """e: (B, n) direct loss gradient w.r.t. node voltages at this step."""
        circ = self.circ
        r = circ.topo.roles
        if self.variant == "random":
            eo = e[:, [r["OUT1"], r["OUT2"]]]
            return e + eo @ self.B
        # local: spread the error backward through links and gates for a few hops
        Gt = G @ self.absMf.T                      # (B, n) each node's total conductance
        L = e.copy()
        gate_gain = base_g * sz * (1.0 - sz) * p["a"][self.g] * drop[:, self.g]
        for _ in range(self.hops):
            Lx = L / Gt
            Lx0 = Lx @ self.O0.T                   # (B, E) value at each edge's first end (0 if boundary)
            Lx1 = Lx @ self.O1.T
            spread = (G * Lx1) @ self.O0 + (G * Lx0) @ self.O1
            gates = (gate_gain * (Lx1[:, self.g] - Lx0[:, self.g])) @ self.Og
            L = e + spread + gates
        return L

    def grads(self, p, V, U, gV, dt):
        """Approximate gradients from eligibility traces, run forward in time."""
        circ = self.circ
        t = circ.topo
        B, T1, n = V.shape
        T = T1 - 1
        E = t.E
        g, gn = self.g, self.gn
        Mf, bd = circ.Mf, circ.bdrop
        base = circ.base_conductance(p)
        base_g = base[g]
        dbase = G_MAX * dsigmoid(p["w"])
        dbase[circ.fixed] = 0.0
        a_g, b_g = p["a"][g], p["b"][g]
        C = circ.capacitance(p)
        dC = (t.cap_max - t.cap_min) * dsigmoid(p["c"])
        k = circ.input_gain(p)
        W, D = circ.W, circ.D
        e0, e1 = self.e0, self.e1
        f0 = self.free0.astype(float)
        f1 = self.free1.astype(float)
        C0 = np.where(self.free0, C[np.minimum(e0, n - 1)], 1.0)
        C1 = np.where(self.free1, C[np.minimum(e1, n - 1)], 1.0)
        # traces
        ew0 = np.zeros((B, E)); ew1 = np.zeros((B, E))
        Eg = g.sum()
        ea0 = np.zeros((B, Eg)); ea1 = np.zeros((B, Eg))
        eb0 = np.zeros((B, Eg)); eb1 = np.zeros((B, Eg))
        ec = np.zeros((B, n))
        ek = np.zeros((B, 2))
        gw = np.zeros(E); ga = np.zeros(Eg); gb = np.zeros(Eg); gc = np.zeros(n); gk = np.zeros(2)
        G = np.broadcast_to(base, (B, E)).copy()
        for s in range(T):
            v = V[:, s]
            u = U[:, s]
            drop = v @ Mf + bd
            z = a_g * v[:, gn] + b_g
            sz = sigmoid(z)
            G[:, g] = base_g * sz
            net = -(G * drop) @ Mf.T
            net[:, W] += k[0] * u[:, 0]
            net[:, D] += k[1] * u[:, 1]
            fv = net / C
            rate = (G @ self.absMf.T) / C            # each node's own relaxation rate
            dec0 = 1.0 - dt * np.where(self.free0, rate[:, np.minimum(e0, n - 1)], 0.0)
            dec1 = 1.0 - dt * np.where(self.free1, rate[:, np.minimum(e1, n - 1)], 0.0)
            dfdG0 = -drop / C0 * f0                  # d f(first end) / d G
            dfdG1 = drop / C1 * f1                   # d f(second end) / d G
            s_all = np.ones((B, E))
            s_all[:, g] = sz
            dGdw = dbase * s_all
            dsz = base_g * sz * (1.0 - sz)
            dGda = dsz * v[:, gn]
            dGdb = dsz
            ew0 = dec0 * ew0 + dt * dfdG0 * dGdw
            ew1 = dec1 * ew1 + dt * dfdG1 * dGdw
            ea0 = dec0[:, g] * ea0 + dt * dfdG0[:, g] * dGda
            ea1 = dec1[:, g] * ea1 + dt * dfdG1[:, g] * dGda
            eb0 = dec0[:, g] * eb0 + dt * dfdG0[:, g] * dGdb
            eb1 = dec1[:, g] * eb1 + dt * dfdG1[:, g] * dGdb
            ec = (1.0 - dt * rate) * ec + dt * (-fv / C) * dC
            ek[:, 0] = (1.0 - dt * rate[:, W]) * ek[:, 0] + dt * u[:, 0] / C[W]
            ek[:, 1] = (1.0 - dt * rate[:, D]) * ek[:, 1] + dt * u[:, 1] / C[D]
            e = gV[:, s + 1]
            if not e.any():
                continue
            L = self.learning_signal(e, G, drop, sz, z, p, base_g)
            L0 = L @ self.O0.T                        # learning signal at each edge's first end
            L1 = L @ self.O1.T
            gw += (L0 * ew0 + L1 * ew1).sum(0)
            ga += (L0[:, g] * ea0 + L1[:, g] * ea1).sum(0)
            gb += (L0[:, g] * eb0 + L1[:, g] * eb1).sum(0)
            gc += (L * ec).sum(0)
            gk[0] += (L[:, W] * ek[:, 0]).sum()
            gk[1] += (L[:, D] * ek[:, 1]).sum()
        full_a = np.zeros_like(p["a"]); full_a[g] = ga
        full_b = np.zeros_like(p["b"]); full_b[g] = gb
        return dict(w=gw, a=full_a, b=full_b, c=gc, k=gk * K_MAX * dsigmoid(p["k"]))
