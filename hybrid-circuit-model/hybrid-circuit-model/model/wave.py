"""The wave circuit (W1): the same physics, wired to make its own waves.

Each line is driven by a ring of three inverting stages: a stage is a small
node pulled up from the source by a link and pulled down to ground by a link
gated by the stage before it, the way transistors make a ring oscillator.
Nothing outside the circuit makes the wave; it comes from the circuit's own
charge moving round the ring.

Line 1: ring A runs at a steady rate. Its first stage gates a pull-up on a
mixer node S1, so S1 rises and falls with the ring without drawing current
from it, and a second gate empties S1 whenever that stage is low, so S1 is a
fresh ramp each cycle. Memory node M1 opens a gated pull-up on S1: a higher
M1 makes the ramp climb faster, so it crosses line 1's gate threshold sooner
and stays above it longer. That gives longer pulses at the same peak voltage,
i.e. a brighter line, and line 1 still switches fully off between pulses. Line 2: memory node M2 opens gated pull-ups on every stage of
ring B, so the ring charges faster and line 2 pulses faster.

The commands write the memory nodes exactly as in M2: "which way" charge on D
flows into M1 or M2 through links gated by "which line" on W. Gates draw no
current, so the memory nodes are never drained by the waves they control.
"""
from __future__ import annotations

import numpy as np

from model.circuit import FIXED, G_LOAD, GATED, LEARNED, Topology

FAST_CAP_MIN = 0.002


def logit(x):
    return float(np.log(x / (1.0 - x)))


def build_wave_topology():
    names = ["W", "D", "M1", "M2", "A1", "A2", "A3", "S1", "B1", "B2", "B3", "OUT1", "OUT2", "OFF"]
    ix = {nm: i for i, nm in enumerate(names)}
    n = len(names)
    SRC, GND = n, n + 1
    rows = []

    def add(i, j, kind=LEARNED, gate=-1, fixed_g=0.0, tag=""):
        rows.append((i, j, kind, gate, fixed_g, tag))

    I = ix
    add(I["OUT1"], GND, FIXED, fixed_g=G_LOAD, tag="load1")
    add(I["OUT2"], GND, FIXED, fixed_g=G_LOAD, tag="load2")
    for nm in ("W", "D", "M1", "M2", "A1", "A2", "A3", "S1", "B1", "B2", "B3", "OFF"):
        add(I[nm], GND, tag=f"leak_{nm}")
    for ring in ("A", "B"):
        for j in range(3):
            me, prev = f"{ring}{j + 1}", f"{ring}{(j - 1) % 3 + 1}"
            add(SRC, I[me], tag=f"up_{me}")
            add(I[me], GND, GATED, I[prev], tag=f"down_{me}")
    for j in range(3):
        add(SRC, I[f"B{j + 1}"], GATED, I["M2"], tag=f"rate_B{j + 1}")
    add(SRC, I["S1"], GATED, I["A1"], tag="follow_S1")
    add(SRC, I["S1"], GATED, I["M1"], tag="lift_S1")
    add(I["S1"], GND, GATED, I["M1"], tag="sink_S1")
    add(I["S1"], GND, GATED, I["A1"], tag="reset_S1")
    add(SRC, I["OUT1"], GATED, I["S1"], tag="drive1")
    add(SRC, I["OUT2"], GATED, I["B1"], tag="drive2")
    add(SRC, I["OUT1"], tag="src_OUT1")
    add(SRC, I["OUT2"], tag="src_OUT2")
    add(SRC, I["OFF"], tag="src_OFF")
    add(I["D"], I["M1"], GATED, I["W"], tag="write_M1")
    add(I["D"], I["M2"], GATED, I["W"], tag="write_M2")
    # push-pull outputs: each line is also pulled to ground while its drive is off, so it
    # falls between pulses whatever hangs on it (a bare LED alone would leave it floating)
    add(I["OUT1"], GND, GATED, I["S1"], tag="pull1")
    add(I["OUT2"], GND, GATED, I["B1"], tag="pull2")

    edges = np.array([[r[0], r[1]] for r in rows], dtype=int)
    cap_min = np.full(n, 0.2)
    cap_min[[I["W"], I["D"]]] = 0.05
    for nm in ("A1", "A2", "A3", "S1", "B1", "B2", "B3", "OUT1", "OUT2"):
        cap_min[I[nm]] = FAST_CAP_MIN
    topo = Topology(
        names=names,
        edges=edges,
        kind=np.array([r[2] for r in rows], dtype=int),
        gate=np.array([r[3] for r in rows], dtype=int),
        fixed_g=np.array([r[4] for r in rows], dtype=float),
        roles=dict(W=I["W"], D=I["D"], OUT1=I["OUT1"], OUT2=I["OUT2"], OFF=I["OFF"],
                   M1=I["M1"], M2=I["M2"], slow=[I["M1"], I["M2"]], H=[]),
        cap_min=cap_min,
    )
    topo.tags = [r[5] for r in rows]
    return topo


def cap_param(topo, node, C):
    """Raw c that gives capacitance C at a node."""
    cmin = np.broadcast_to(topo.cap_min, (topo.n,))[node]
    return logit((C - cmin) / (topo.cap_max - cmin))


def designed_wave_params(topo, ring_a=None, ring_b=None, mix=None, drive=None):
    """A designer's starting point. Every value is still learned afterwards."""
    E = topo.E
    tags = topo.tags
    t = {tg: e for e, tg in enumerate(tags)}
    ix = {nm: i for i, nm in enumerate(topo.names)}
    w = np.full(E, -6.0)            # unlisted links start nearly open-circuit
    a = np.zeros(E)
    b = np.zeros(E)
    c = np.zeros(topo.n)
    ra = dict(C=0.008, up=0.30, down=0.95, gain=25.0, theta=0.5)
    rb = dict(C=0.010, up=0.04, rate=0.35, down=0.95, gain=25.0, theta=0.5, m_gain=6.0, m_theta=0.5)
    mx = dict(C=0.008, follow=0.10, gain=30.0, theta=0.47, lift=0.5, m_gain=6.0, m_theta=0.5,
              sink=0.0025, leak=0.02, reset=0.95)
    dr = dict(drive=0.9, gain=25.0, theta1=0.5, theta2=0.6, C_out=0.003)
    ra.update(ring_a or {})
    rb.update(ring_b or {})
    mx.update(mix or {})
    dr.update(drive or {})

    def set_link(tag, G):
        w[t[tag]] = logit(G)

    def set_gate(tag, gain, theta):
        a[t[tag]] = gain
        b[t[tag]] = -gain * theta

    for j in (1, 2, 3):
        set_link(f"up_A{j}", ra["up"])
        set_link(f"down_A{j}", ra["down"])
        set_gate(f"down_A{j}", ra["gain"], ra["theta"])
        c[ix[f"A{j}"]] = cap_param(topo, ix[f"A{j}"], ra["C"])
        set_link(f"up_B{j}", rb["up"])
        set_link(f"rate_B{j}", rb["rate"])
        set_gate(f"rate_B{j}", rb["m_gain"], rb["m_theta"])
        set_link(f"down_B{j}", rb["down"])
        set_gate(f"down_B{j}", rb["gain"], rb["theta"])
        c[ix[f"B{j}"]] = cap_param(topo, ix[f"B{j}"], rb["C"])
    set_link("follow_S1", mx["follow"])
    set_gate("follow_S1", mx["gain"], mx["theta"])
    set_link("lift_S1", mx["lift"])
    set_gate("lift_S1", mx["m_gain"], mx["m_theta"])
    set_link("sink_S1", mx["sink"])
    set_gate("sink_S1", -mx["m_gain"], mx["m_theta"])
    set_link("leak_S1", mx["leak"])
    set_link("reset_S1", mx["reset"])
    set_gate("reset_S1", -mx["gain"], mx["theta"])
    c[ix["S1"]] = cap_param(topo, ix["S1"], mx["C"])
    set_link("drive1", dr["drive"])
    set_gate("drive1", dr["gain"], dr["theta1"])
    set_link("drive2", dr["drive"])
    set_gate("drive2", dr["gain"], dr["theta2"])
    set_link("pull1", dr["drive"])
    set_gate("pull1", -dr["gain"], dr["theta1"])
    set_link("pull2", dr["drive"])
    set_gate("pull2", -dr["gain"], dr["theta2"])
    for nm in ("OUT1", "OUT2"):
        c[ix[nm]] = cap_param(topo, ix[nm], dr["C_out"])
    # commands, exactly as in the M2 design
    for nm, leak_w in (("W", 2.2), ("D", -1.1)):
        w[t[f"leak_{nm}"]] = leak_w
        c[ix[nm]] = -4.0
    for nm, sign in (("M1", -1.0), ("M2", 1.0)):     # line 1 is selected by W < 0
        e = t[f"write_{nm}"]
        w[e], a[e], b[e] = 2.0, 8.0 * sign, -5.0
        c[ix[nm]] = 0.0
    w[t["src_OFF"]] = -6.0
    w[t["leak_OFF"]] = 0.0
    k = np.zeros(2)
    return dict(w=w, a=a, b=b, c=c, k=k)


def port_params(p_old, topo):
    """Carry parameters trained on the wiring before the push-pull outputs were added."""
    p = designed_wave_params(topo)
    E_old = len(p_old["w"])
    for key in ("w", "a", "b"):
        p[key][:E_old] = p_old[key]
    p["c"] = p_old["c"].copy()
    p["k"] = p_old["k"].copy()
    return p


def crossings(x, level, dt):
    """Times at which x rises through level, linearly interpolated."""
    above = x >= level
    idx = np.where(~above[:-1] & above[1:])[0]
    frac = (level - x[idx]) / np.maximum(x[idx + 1] - x[idx], 1e-12)
    return (idx + frac) * dt


def measure(x, dt):
    """Pulse rate (Hz), pulse width share (0-1), peak and trough of one line over a window."""
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    mid = 0.5 * (lo + hi)
    ups = crossings(x, mid, dt)
    rate = (len(ups) - 1) / (ups[-1] - ups[0]) if len(ups) >= 2 else 0.0
    if len(ups) >= 2:
        i0, i1 = int(np.ceil(ups[0] / dt)), int(np.floor(ups[-1] / dt))
        width = float((x[i0:i1] >= mid).mean())
    else:
        width = float((x >= mid).mean())
    return dict(rate=float(rate), width=width, peak=float(hi), trough=float(lo), mean=float(x.mean()))
