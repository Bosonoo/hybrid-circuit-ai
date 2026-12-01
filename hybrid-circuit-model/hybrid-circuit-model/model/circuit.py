"""The circuit model.

The model is a network of free nodes joined by links. Each link is a
conductance: a virtual weight that current flows through. Two boundary nodes
are held fixed: the source at V_S and ground at 0 V. A link carries the
current G * (voltage drop). A gated link's conductance is opened or closed by
another node's voltage, like a transistor. Every free node stores charge on
its capacitance, and that charge is what carries the state through time.

Node numbering: free nodes 0..n-1, then SRC = n, GND = n + 1.

Charge conservation at every free node i:

    C_i dv_i/dt = sum_j G_ij(t) (v_j - v_i) + I_cmd_i(t)

where the sum includes links to the source and to ground (leaks and loads).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

V_S = 1.0       # source voltage, normalised units
G_MAX = 1.0     # largest conductance a learned link can reach
G_LOAD = 0.5    # fixed load on each real line (LED plus the DAC's 75 ohms)
K_MAX = 2.0     # largest gain from a command stream to its node's current

FIXED, LEARNED, GATED = 0, 1, 2


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def dsigmoid(x):
    s = sigmoid(x)
    return s * (1.0 - s)


@dataclass
class Topology:
    """Which nodes exist, which links join them, and which links are gated."""

    names: list
    edges: np.ndarray      # (E, 2) node indices in extended numbering
    kind: np.ndarray       # (E,) FIXED, LEARNED or GATED
    gate: np.ndarray       # (E,) gate node of a GATED link, else -1
    fixed_g: np.ndarray    # (E,) conductance of a FIXED link
    roles: dict = field(default_factory=dict)
    cap_min: object = 0.2          # float or per-node array
    cap_max: float = 2.0

    @property
    def n(self):
        return len(self.names)

    @property
    def src(self):
        return self.n

    @property
    def gnd(self):
        return self.n + 1

    @property
    def E(self):
        return len(self.edges)

    def incidence(self):
        """M[node, edge] = +1 at the link's first node, -1 at its second."""
        M = np.zeros((self.n + 2, self.E))
        M[self.edges[:, 0], np.arange(self.E)] = 1.0
        M[self.edges[:, 1], np.arange(self.E)] = -1.0
        return M

    def describe(self):
        k = self.kind
        return (f"{self.n} nodes, {self.E} links "
                f"({(k == LEARNED).sum()} learned, {(k == GATED).sum()} gated, "
                f"{(k == FIXED).sum()} fixed)")


def build_topology(seed=0, n_hidden=11, p_hh=0.3, p_ho=0.4, p_ch=0.5,
                   n_slow=4, n_random_gates=8):
    """Wire a circuit.

    The wiring gives the circuit the kinds of connection a solution needs:
    command-gated links into a few candidate slow nodes, and those nodes
    gating the source paths to the two lines. Every value on every link is
    learned, and random extra links and gates are added on top.
    """
    rng = np.random.default_rng(seed)
    names = ["W", "D"] + [f"H{i + 1}" for i in range(n_hidden)] + ["OUT1", "OUT2", "OFF"]
    n = len(names)
    SRC, GND = n, n + 1
    W, D = 0, 1
    H = list(range(2, 2 + n_hidden))
    OUT1, OUT2, OFF = n - 3, n - 2, n - 1

    rows = []

    def add(i, j, kind=LEARNED, gate=-1, fixed_g=0.0):
        rows.append((i, j, kind, gate, fixed_g))

    # the two real lines' loads
    add(OUT1, GND, FIXED, fixed_g=G_LOAD)
    add(OUT2, GND, FIXED, fixed_g=G_LOAD)
    # leaks to ground; OFF's leak is the drain
    for i in [W, D] + H + [OFF]:
        add(i, GND)
    # source links
    for i in H + [OUT1, OUT2, OFF]:
        add(SRC, i)
    # command nodes to hidden nodes
    for c in (W, D):
        for h in H:
            if rng.random() < p_ch:
                add(c, h)
    # hidden to hidden
    for x in range(len(H)):
        for y in range(x + 1, len(H)):
            if rng.random() < p_hh:
                add(H[x], H[y])
    # hidden to outputs
    for h in H:
        for o in (OUT1, OUT2, OFF):
            if rng.random() < p_ho:
                add(h, o)
    # structured gated candidates (all values learned)
    slow = H[:n_slow]
    for m in slow:
        add(D, m, GATED, W)        # "which way" into a slow node, gated by "which line"
    for m in slow:
        add(SRC, OUT1, GATED, m)   # a slow node opens the source path to line 1
        add(SRC, OUT2, GATED, m)   # ... or to line 2
    # random gated links
    pool = [W, D] + H
    targets = H + [OUT1, OUT2, OFF]
    for _ in range(n_random_gates):
        i, j = rng.choice(targets, 2, replace=False)
        add(int(i), int(j), GATED, int(rng.choice(pool)))

    rows = np.array(rows, dtype=float)
    cap_min = np.full(n, 0.2)
    cap_min[[W, D]] = 0.05          # command nodes may be fast
    topo = Topology(
        names=names,
        edges=rows[:, :2].astype(int),
        kind=rows[:, 2].astype(int),
        gate=rows[:, 3].astype(int),
        fixed_g=rows[:, 4],
        roles=dict(W=W, D=D, OUT1=OUT1, OUT2=OUT2, OFF=OFF, H=H, slow=slow),
        cap_min=cap_min,
    )
    return topo


def init_params(topo, seed=0):
    """Raw (unconstrained) parameters. Physical values come from the transforms below."""
    rng = np.random.default_rng(seed + 1000)
    E = topo.E
    w = rng.normal(-1.0, 0.5, E)
    leak = (topo.edges[:, 1] == topo.gnd) & (topo.kind != FIXED)
    w[leak] = rng.normal(-2.5, 0.3, leak.sum())
    gated = topo.kind == GATED
    a = np.where(gated, rng.normal(0.0, 3.0, E), 0.0)
    b = np.where(gated, rng.normal(-2.0, 0.5, E), 0.0)   # gates start mostly closed
    c = rng.normal(0.0, 1.0, topo.n)
    k = np.zeros(2)
    return dict(w=w, a=a, b=b, c=c, k=k)


def designed_params(topo, seed=0):
    """A circuit designer's starting point; training then sets every value.

    Half of the slow nodes are assigned to line 1 and half to line 2. Each
    slow node starts nearly isolated (so it holds charge), with its
    "which way" link opening for its own line's "which line" sign, and with
    its gate on its own line's source path. Everything else starts as in
    init_params.
    """
    p = init_params(topo, seed)
    t, r = topo, topo.roles
    W, D, OUT1, OUT2 = r["W"], r["D"], r["OUT1"], r["OUT2"]
    # command nodes: small capacitance so they swing; W relaxes faster than D,
    # so a slow node's gate shuts before D's charge drains back out of it
    for node, leak_w in ((W, 2.2), (D, -1.1)):
        touches = np.where((t.edges == node).any(axis=1) & (t.kind == LEARNED))[0]
        p["w"][touches] = -4.0
        leak = np.where((t.edges[:, 0] == node) & (t.edges[:, 1] == t.gnd))[0]
        p["w"][leak] = leak_w
        p["c"][node] = -4.0
    for idx, m in enumerate(r["slow"]):
        own, other = (OUT1, OUT2) if idx % 2 == 0 else (OUT2, OUT1)
        sign = -1.0 if own == OUT1 else 1.0          # line 1 is selected by W < 0
        touches = np.where((t.edges == m).any(axis=1))[0]
        p["w"][touches] = -6.0                         # isolate the node
        p["c"][m] = 0.0                                # medium capacitance
        for e in np.where(t.kind == GATED)[0]:
            i, j = t.edges[e]
            if t.gate[e] == W and {i, j} == {D, m}:
                p["w"][e], p["a"][e], p["b"][e] = 2.0, 8.0 * sign, -5.0
            if t.gate[e] == m and t.src in (i, j) and own in (i, j):
                p["w"][e], p["a"][e], p["b"][e] = 0.5, 4.0, -2.0
            if t.gate[e] == m and t.src in (i, j) and other in (i, j):
                p["w"][e], p["a"][e], p["b"][e] = -6.0, 0.0, -2.0
    return p


def copy_params(p):
    return {key: val.copy() for key, val in p.items()}


class Circuit:
    """Evaluates the circuit's physics for a batch of states."""

    def __init__(self, topo):
        self.topo = topo
        M = topo.incidence()
        self.Mf = M[: topo.n]                  # (n, E)
        self.Mb = M[topo.n:]                   # (2, E)
        self.vb = np.array([V_S, 0.0])
        self.bdrop = self.vb @ self.Mb         # boundary part of each link's drop
        self.gated = topo.kind == GATED
        self.fixed = topo.kind == FIXED
        self.gate_nodes = topo.gate[self.gated]
        self.W = topo.roles["W"]
        self.D = topo.roles["D"]

    # ---- physical values from raw parameters ----
    def capacitance(self, p):
        t = self.topo
        return t.cap_min + (t.cap_max - t.cap_min) * sigmoid(p["c"])

    def input_gain(self, p):
        return K_MAX * sigmoid(p["k"])

    def base_conductance(self, p):
        base = G_MAX * sigmoid(p["w"])
        return np.where(self.fixed, self.topo.fixed_g, base)

    def gate_input(self, p, v):
        """z for each gated link: a * v_gate + b, shape (B, Eg)."""
        return p["a"][self.gated] * v[..., self.gate_nodes] + p["b"][self.gated]

    def conductances(self, p, v):
        """Every link's conductance at state v, shape (B, E)."""
        base = self.base_conductance(p)
        G = np.broadcast_to(base, v.shape[:-1] + (self.topo.E,)).copy()
        if self.gated.any():
            G[..., self.gated] *= sigmoid(self.gate_input(p, v))
        return G

    def drops(self, v):
        """Voltage drop across each link, shape (B, E)."""
        return v @ self.Mf + self.bdrop

    def injected(self, p, u):
        """Command currents: u is (B, 2) = (which line, which way)."""
        I = np.zeros(u.shape[:-1] + (self.topo.n,))
        k = self.input_gain(p)
        I[..., self.W] = k[0] * u[..., 0]
        I[..., self.D] = k[1] * u[..., 1]
        return I

    def net_current(self, p, v, u):
        G = self.conductances(p, v)
        return -(G * self.drops(v)) @ self.Mf.T + self.injected(p, u)

    def f(self, p, v, u):
        """dv/dt for a batch of states v (B, n) and command values u (B, 2)."""
        return self.net_current(p, v, u) / self.capacitance(p)

    def laplacian_form(self, p, v_gates, u):
        """With gates frozen at v_gates: C dv/dt = -L v + r.

        L (B,n,n) is the symmetric conductance matrix of the free nodes and
        r (B,n) the current pushed in from the source and the command streams.
        """
        G = self.conductances(p, v_gates)
        L = np.einsum("ie,be,je->bij", self.Mf, G, self.Mf)
        r = -(G * self.bdrop) @ self.Mf.T + self.injected(p, u)
        return L, r

    def linear_form(self, p, v_gates, u):
        """With gates frozen at v_gates: dv/dt = A v + b. Returns A (B,n,n), b (B,n)."""
        G = self.conductances(p, v_gates)
        C = self.capacitance(p)
        A = -np.einsum("ie,be,je->bij", self.Mf, G, self.Mf) / C[:, None]
        b = (-(G * self.bdrop) @ self.Mf.T + self.injected(p, u)) / C
        return A, b

    # ---- what the outside world sees ----
    def output_edges(self):
        """Indices of the three links that carry the outputs to ground."""
        t, r = self.topo, self.topo.roles
        idx = []
        for node in (r["OUT1"], r["OUT2"], r["OFF"]):
            hit = np.where((t.edges[:, 0] == node) & (t.edges[:, 1] == t.gnd))[0]
            idx.append(int(hit[0]))
        return idx

    def output_currents(self, p, v):
        """Current through line 1's load, line 2's load and the drain, shape (..., 3)."""
        G = self.conductances(p, v)
        cur = G * self.drops(v)
        return cur[..., self.output_edges()]

    def levels(self, v):
        """The two real lines' voltages, shape (..., 2)."""
        r = self.topo.roles
        return np.stack([v[..., r["OUT1"]], v[..., r["OUT2"]]], axis=-1)
