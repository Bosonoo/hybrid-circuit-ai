"""The circuit in matrix form, for the GPU (PyTorch).

This covers circuits made only of rail links: every link runs from a node to
the source or to ground, and other nodes act only as gates. The physics is the
same as model/circuit.py:

    C_i dv_i/dt = sum_links G (v_rail - v_i) + I_i

and so is the step. With the gates held, each node's exact solution over the
step is one exponential (see model/block_update.py), and the gates are re-read
at the step's midpoint exactly as in exact_step. A rail-only circuit stepped
here in 64-bit agrees with exact_step to rounding error
(tests/test_gpu_circuit.py).

What makes it a matrix: a gate signal belongs to the node that drives it,

    s_d = sigmoid(a_d * v[gate_node_d] + b_d)

and a link has only a strength, like transistors of different widths on one
gate wire. A node's conductance to each rail is then a matrix product,

    to the source:  up = up0 + s @ Wu.T        to ground:  dn = dn0 + s @ Wd.T

which is the operation a GPU is built for. Every weight is still a conductance,
and none is negative. One node may drive several gate signals with different
thresholds (gates_per_node), and a signal with negative `a` opens when its node
is low.

    gc = GateCircuit.dense(4096).to("cuda")          # every node gates every node
    gc = GateCircuit.from_circuit(circ, p)           # an existing rail-only circuit, exactly
    v = gc.step(v, I, dt)                            # v, I: (B, n); I = injected currents

Numbers: keep the state v in 64-bit. The big weight matrix may be 32-bit
(physical(weight_dtype=torch.float32)); small slow changes, such as a held
memory node's drift, are then still exact, where a 32-bit state would lose them.
Node-to-node links (W1's two write links, RC filter pairs) are not covered:
those circuits stay on exact_step / block_step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .circuit import FIXED, G_MAX, GATED, LEARNED, V_S, Circuit, Topology


_TINY = 1e-30      # stands in for the conductance of a node with no links, so it still charges from its current


def _logit(x):
    return float(np.log(x / (1.0 - x)))


@dataclass
class Physical:
    """The circuit's physical values, worked out once from the raw parameters."""

    W: torch.Tensor     # (2n, D) gated conductances: rows 0..n-1 from the source, n..2n-1 to ground
    a: torch.Tensor     # (D,) gate gain
    b: torch.Tensor     # (D,) gate offset
    C: torch.Tensor     # (n,) capacitance
    up0: torch.Tensor   # (n,) ungated conductance to the source
    dn0: torch.Tensor   # (n,) ungated conductance to ground
    g0: torch.Tensor    # (2n,) up0 then dn0, laid out like the rows of W
    neg_inv_C: torch.Tensor   # (n,) -1 / C


class GateCircuit(nn.Module):
    """n nodes, D gate signals; raw parameters as in model/circuit.py (conductance = G_MAX * sigmoid(w))."""

    def __init__(self, n, gate_node, cap_min=0.02, cap_max=0.5, weight_dtype=torch.float32):
        super().__init__()
        gate_node = torch.as_tensor(np.asarray(gate_node), dtype=torch.long)
        n, D = int(n), int(gate_node.numel())
        self.n, self.D, self.cap_max = n, D, float(cap_max)
        self.identity_gates = D == n and bool((gate_node == torch.arange(n)).all())
        f8 = torch.float64
        self.register_buffer("gate_node", gate_node)
        self.register_buffer("cap_min", torch.as_tensor(np.broadcast_to(np.asarray(cap_min, dtype=float), (n,)).copy(), dtype=f8))
        # gated links: closed until set (sigmoid(-30) is about 1e-13)
        self.w_up = nn.Parameter(torch.full((n, D), -30.0, dtype=weight_dtype))
        self.w_dn = nn.Parameter(torch.full((n, D), -30.0, dtype=weight_dtype))
        self.a = nn.Parameter(torch.zeros(D, dtype=f8))
        self.b = nn.Parameter(torch.zeros(D, dtype=f8))
        self.c = nn.Parameter(torch.zeros(n, dtype=f8))
        # ungated links: a pull-up from the source and a leak to ground on every node
        self.w_bias = nn.Parameter(torch.full((n,), -30.0, dtype=f8))
        self.w_leak = nn.Parameter(torch.full((n,), -30.0, dtype=f8))
        self.register_buffer("bias_on", torch.ones(n, dtype=f8))
        self.register_buffer("leak_on", torch.ones(n, dtype=f8))
        # constant conductances and wiring masks, used when an existing circuit is brought over
        self.register_buffer("up_fixed", torch.zeros(n, dtype=f8))
        self.register_buffer("dn_fixed", torch.zeros(n, dtype=f8))
        self.register_buffer("mask_up", None)
        self.register_buffer("mask_dn", None)

    # ---- building one ----
    @classmethod
    def dense(cls, n, gates_per_node=1, seed=0, cap_min=0.02, cap_max=0.5, drive=1.0,
              weight_dtype=torch.float32, device="cpu"):
        """Every node is gated by every gate signal, with random starting values.

        `drive` is roughly each node's conductance to each rail when about a third
        of the gates are open, so time constants start near C / drive.
        """
        gc = cls(n, np.tile(np.arange(n), gates_per_node), cap_min, cap_max, weight_dtype).to(device)
        g = torch.Generator(device=device).manual_seed(seed)
        mean = _logit(min(0.5, drive / (0.3 * gc.D)))

        def rand(*shape):
            return torch.rand(*shape, generator=g, device=device, dtype=torch.float64)

        with torch.no_grad():
            for w in (gc.w_up, gc.w_dn):
                w.copy_(torch.empty(w.shape, device=device, dtype=torch.float32).normal_(mean, 1.0, generator=g))
            sign = torch.where(rand(gc.D) < 0.5, -1.0, 1.0)
            gain = sign * (6.0 + 6.0 * rand(gc.D))
            gc.a.copy_(gain)
            gc.b.copy_(-gain * (0.3 + 0.4 * rand(gc.D)))          # thresholds between 0.3 and 0.7
            gc.c.copy_(torch.randn(n, generator=g, device=device, dtype=torch.float64))
            gc.w_bias.fill_(_logit(0.02))
            gc.w_leak.fill_(_logit(0.02))
        return gc

    @classmethod
    def from_circuit(cls, circ, p):
        """An existing rail-only circuit (model/circuit.py) in matrix form, with the same values.

        Each gated link becomes one gate signal with that link's own a and b.
        """
        topo = circ.topo
        n = topo.n
        edges = np.asarray(topo.edges, dtype=int)
        if (edges < n).all(axis=1).any():
            raise ValueError("this circuit has node-to-node links; the matrix form covers rail links only")
        gated = np.nonzero(np.asarray(topo.kind) == GATED)[0]
        D = len(gated)
        gc = cls(n, np.asarray(topo.gate)[gated], cap_min=topo.cap_min, cap_max=topo.cap_max,
                 weight_dtype=torch.float64)
        w_up, w_dn = np.full((n, D), -30.0), np.full((n, D), -30.0)
        m_up, m_dn = np.zeros((n, D)), np.zeros((n, D))
        up_fixed, dn_fixed = np.zeros(n), np.zeros(n)
        base = circ.base_conductance(p)
        column = {int(e): d for d, e in enumerate(gated)}
        for e, (i, j) in enumerate(edges):
            if i >= n and j >= n:
                continue                                           # source straight to ground: touches no node
            node, rail = (i, j) if i < n else (j, i)
            to_source = rail == topo.src
            if e in column:
                (w_up if to_source else w_dn)[node, column[e]] = p["w"][e]
                (m_up if to_source else m_dn)[node, column[e]] = 1.0
            elif to_source:
                up_fixed[node] += base[e]
            else:
                dn_fixed[node] += base[e]
        with torch.no_grad():
            gc.w_up.copy_(torch.as_tensor(w_up))
            gc.w_dn.copy_(torch.as_tensor(w_dn))
            gc.a.copy_(torch.as_tensor(np.asarray(p["a"])[gated]))
            gc.b.copy_(torch.as_tensor(np.asarray(p["b"])[gated]))
            gc.c.copy_(torch.as_tensor(np.asarray(p["c"])))
            gc.up_fixed.copy_(torch.as_tensor(up_fixed))
            gc.dn_fixed.copy_(torch.as_tensor(dn_fixed))
            gc.bias_on.zero_()
            gc.leak_on.zero_()
        gc.mask_up, gc.mask_dn = torch.as_tensor(m_up), torch.as_tensor(m_dn)
        return gc

    def to_circuit(self):
        """This circuit as a model/circuit.py Circuit and parameters (small circuits; used to check it)."""
        n, D = self.n, self.D
        if n * D > 200_000:
            raise ValueError("too many links to write out one by one")
        num = lambda t: t.detach().cpu().double().numpy()        # noqa: E731
        w_up, w_dn, a, b = num(self.w_up), num(self.w_dn), num(self.a), num(self.b)
        m_up = np.ones((n, D)) if self.mask_up is None else num(self.mask_up)
        m_dn = np.ones((n, D)) if self.mask_dn is None else num(self.mask_dn)
        gate = self.gate_node.cpu().numpy()
        SRC, GND = n, n + 1
        rows, w, aa, bb = [], [], [], []

        def add(i, j, kind, g=-1, fixed=0.0, wv=0.0, av=0.0, bv=0.0):
            rows.append((i, j, kind, g, fixed))
            w.append(wv), aa.append(av), bb.append(bv)

        for i in range(n):
            for d in range(D):
                if m_up[i, d]:
                    add(SRC, i, GATED, int(gate[d]), wv=w_up[i, d], av=a[d], bv=b[d])
                if m_dn[i, d]:
                    add(i, GND, GATED, int(gate[d]), wv=w_dn[i, d], av=a[d], bv=b[d])
            if num(self.bias_on)[i]:
                add(SRC, i, LEARNED, wv=num(self.w_bias)[i])
            if num(self.leak_on)[i]:
                add(i, GND, LEARNED, wv=num(self.w_leak)[i])
            if num(self.up_fixed)[i]:
                add(SRC, i, FIXED, fixed=num(self.up_fixed)[i])
            if num(self.dn_fixed)[i]:
                add(i, GND, FIXED, fixed=num(self.dn_fixed)[i])
        topo = Topology(names=[f"N{i}" for i in range(n)], edges=np.array([[r[0], r[1]] for r in rows], dtype=int),
                        kind=np.array([r[2] for r in rows], dtype=int), gate=np.array([r[3] for r in rows], dtype=int),
                        fixed_g=np.array([r[4] for r in rows], dtype=float),
                        roles=dict(W=0, D=min(1, n - 1), OUT1=0, OUT2=0, OFF=0),
                        cap_min=num(self.cap_min), cap_max=self.cap_max)
        p = dict(w=np.array(w), a=np.array(aa), b=np.array(bb), c=num(self.c), k=np.zeros(2))
        return Circuit(topo), p

    @property
    def links(self):
        gated = 2 * self.n * self.D if self.mask_up is None else int(self.mask_up.sum() + self.mask_dn.sum())
        return gated + int(self.bias_on.sum() + self.leak_on.sum())

    # ---- running it ----
    def physical(self, weight_dtype=None, state_dtype=None):
        """Conductances and capacitances from the raw parameters. Work it out once per run, not per step."""
        Wu = G_MAX * torch.sigmoid(self.w_up)
        Wd = G_MAX * torch.sigmoid(self.w_dn)
        if self.mask_up is not None:
            Wu, Wd = Wu * self.mask_up.to(Wu.dtype), Wd * self.mask_dn.to(Wd.dtype)
        W = torch.cat([Wu, Wd], dim=0)
        if weight_dtype is not None:
            W = W.to(weight_dtype)
        sd = state_dtype or self.c.dtype
        C = self.cap_min + (self.cap_max - self.cap_min) * torch.sigmoid(self.c)
        up0 = self.up_fixed + G_MAX * torch.sigmoid(self.w_bias) * self.bias_on
        dn0 = self.dn_fixed + G_MAX * torch.sigmoid(self.w_leak) * self.leak_on
        C, up0, dn0 = C.to(sd), up0.to(sd), dn0.to(sd)
        return Physical(W, self.a.to(sd), self.b.to(sd), C, up0, dn0, torch.cat([up0, dn0]), -1.0 / C)

    def one_pass(self, P, v_gates, v, I, k):
        """Exact solution over the step from v, with the gates frozen at v_gates. k = -dt / C.

        With total conductance g and settling level v_inf = (V_S * up + I) / g, the node relaxes
        towards v_inf:  v' = v_inf + (v - v_inf) exp(-g dt / C)  =  v - expm1(g k) (v_inf - v).
        """
        vg = v_gates if self.identity_gates else v_gates[:, self.gate_node]
        s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))             # (B, D) gate signals
        if P.W.dtype == v.dtype:
            G = s @ P.W.T + P.g0                                   # (B, 2n): the one big operation
        else:
            G = (s.to(P.W.dtype) @ P.W.T).to(v.dtype) + P.g0
        up = G[:, :self.n]
        total = (up + G[:, self.n:]).clamp_min(_TINY)
        drive = up + I if V_S == 1.0 else V_S * up + I
        return torch.addcmul(v, torch.expm1(total * k), drive / total - v, value=-1.0)

    def step(self, v, I, dt, P=None, midpoint_gates=True):
        """One exact step. v and I are (B, n); I is the current pushed into each node."""
        if P is None:
            P = self.physical(state_dtype=v.dtype)
        k = P.neg_inv_C * dt
        v1 = self.one_pass(P, v, v, I, k)
        if midpoint_gates:
            v1 = self.one_pass(P, torch.lerp(v, v1, 0.5), v, I, k)
        return v1

    def run(self, v, steps, dt, current=None, record=None, P=None):
        """Many steps. current: None, a (B, n) tensor, or a function of the step number.

        Returns the last state and, if record lists node numbers, their voltages (B, steps + 1, len(record)).
        """
        if P is None:
            P = self.physical(state_dtype=v.dtype)
        zero = torch.zeros_like(v)
        out = [v[:, record]] if record is not None else None
        for s in range(steps):
            I = zero if current is None else (current(s) if callable(current) else current)
            v = self.step(v, I, dt, P)
            if record is not None:
                out.append(v[:, record])
        return v, (torch.stack(out, dim=1) if record is not None else None)
