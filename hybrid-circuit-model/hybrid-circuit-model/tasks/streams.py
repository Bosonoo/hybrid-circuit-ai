"""Turning the four commands into two continuous input streams.

Each command is two bits: the first picks the line, the second the direction.
It becomes one smooth pulse on each of two streams, "which line" and
"which way", each +1 or -1. Both streams sit at 0 between commands, so a 0 bit
is never confused with silence.
"""
from __future__ import annotations

import numpy as np

PULSE = 0.100   # pulse length, seconds
RISE = 0.020    # rise and fall time, seconds

# command -> (which line, which way); line -1 = line 1, +1 = line 2; way +1 = up
COMMANDS = {
    "00": (-1.0, -1.0),   # line 1 down
    "01": (-1.0, +1.0),   # line 1 up
    "10": (+1.0, -1.0),   # line 2 down
    "11": (+1.0, +1.0),   # line 2 up
}
NAMES = {"00": "line 1 down", "01": "line 1 up", "10": "line 2 down", "11": "line 2 up"}


def pulse_shape(s):
    """Raised-cosine pulse; s = time since onset (any shape array)."""
    s = np.asarray(s, dtype=float)
    out = np.zeros_like(s)
    rise = (s >= 0) & (s < RISE)
    flat = (s >= RISE) & (s < PULSE - RISE)
    fall = (s >= PULSE - RISE) & (s < PULSE)
    out[rise] = 0.5 * (1.0 - np.cos(np.pi * s[rise] / RISE))
    out[flat] = 1.0
    out[fall] = 0.5 * (1.0 + np.cos(np.pi * (s[fall] - (PULSE - RISE)) / RISE))
    return out


def make_events(command_lists, time_lists):
    """Pack per-sequence commands into an array (B, K, 3) of [onset, line, way].

    Unused slots get onset = +inf, so they never fire.
    """
    B = len(command_lists)
    K = max(1, max(len(c) for c in command_lists))
    ev = np.zeros((B, K, 3))
    ev[:, :, 0] = np.inf
    for b, (cmds, times) in enumerate(zip(command_lists, time_lists)):
        for k, (c, t) in enumerate(zip(cmds, times)):
            line, way = COMMANDS[c]
            ev[b, k] = (t, line, way)
    return ev


def stream_fn(events):
    """Continuous streams u(t) -> (B, 2) for an events array from make_events."""
    onset = events[..., 0]
    line = events[..., 1]
    way = events[..., 2]

    def u(t):
        sh = pulse_shape(t - onset)
        return np.stack([(sh * line).sum(-1), (sh * way).sum(-1)], axis=-1)

    return u


def stream_array(events, duration, dt, midpoint=False):
    """The streams sampled on a grid: (B, T, 2), at t = s*dt (or s*dt + dt/2)."""
    u = stream_fn(events)
    steps = int(round(duration / dt))
    off = 0.5 * dt if midpoint else 0.0
    return np.stack([u(s * dt + off) for s in range(steps)], axis=1)
