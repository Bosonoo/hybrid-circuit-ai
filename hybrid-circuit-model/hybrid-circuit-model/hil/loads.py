"""What hangs on each real line, as the model sees it (M5).

The bridge drives each line from its DAC: a voltage source behind 75 ohms.
LineLoads gives, for each line, the current the line draws as a function of
the DAC's raw voltage, and its slope, in model units. Training can then put
the real load on the model's output nodes instead of the fixed 0.5
conductance the model was first trained with.

Two kinds of curve:
  resistor   I = V / (75 + R)
  diode      V = alpha + nvt * ln(I) + (75 + Rs) * I     (an LED, with any series resistance)

They come from the simulated board (from_board) or from a calibration sweep
of the real board (from_calibration, which fits one curve per line).
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from hil import protocol as P
from hil.board_sim import R_OUT
from model.circuit import G_LOAD

V_UNIT = 3.3                                           # model voltage 1.0 = 3.3 V
REF_LOAD_OHMS = 220.0                                  # the resistor that matches the 0.5 model load
I_UNIT = V_UNIT / ((R_OUT + REF_LOAD_OHMS) * G_LOAD)   # amps per model current unit (22.4 mA)
CAP_VOLTS = 12 * P.V_PER_CODE                          # the bridge's default ceiling, 2.64 V


def tied_topology(topo):
    """The topology without its two fixed line loads: the real lines take their place."""
    r = topo.roles
    fixed_g = topo.fixed_g.copy()
    for node in (r["OUT1"], r["OUT2"]):
        hit = np.where((topo.edges[:, 0] == node) & (topo.edges[:, 1] == topo.gnd))[0]
        fixed_g[hit] = 0.0
    return dataclasses.replace(topo, fixed_g=fixed_g)


@dataclasses.dataclass
class Curve:
    kind: str                 # "resistor", "diode" or "open"
    r: float = REF_LOAD_OHMS  # resistor: its resistance; diode: series resistance beyond the 75 ohms
    alpha: float = 0.0        # diode only
    nvt: float = 0.052        # diode only

    def amps(self, v_oc):
        """Current (A) drawn at DAC raw voltages v_oc (volts)."""
        v = np.asarray(v_oc, dtype=float)
        if self.kind == "open":
            return np.zeros_like(v)
        rt = R_OUT + self.r
        if self.kind == "resistor":
            return np.maximum(v, 0.0) / rt
        vp = np.maximum(v, 1e-6)
        # solve alpha + nvt*y + rt*exp(y) = v for y = ln(I); Newton, starting above the root
        y = np.minimum((vp - self.alpha) / self.nvt, np.log(vp / rt))
        for _ in range(60):
            e = np.exp(y)
            y = np.clip(y - (self.alpha + self.nvt * y + rt * e - vp) / (self.nvt + rt * e), -80.0, 5.0)
        return np.where(v > 0, np.exp(y), 0.0)

    def describe(self):
        if self.kind == "open":
            return "nothing connected"
        if self.kind == "resistor":
            return f"resistor {self.r:.0f} ohm"
        v10 = self.alpha + self.nvt * math.log(0.010)
        return f"LED: {v10:.2f} V at 10 mA, {self.nvt * 1000:.0f} mV per e-fold, {self.r:.0f} ohm in series"


def board_curve(kind="led", r=REF_LOAD_OHMS):
    """The curve the simulated board uses for a load kind."""
    if kind == "resistor":
        return Curve("resistor", r)
    alpha = 1.9 - 0.052 * math.log(0.010)       # board_sim.led_current: 10 mA at 1.9 V
    return Curve("diode", r if kind == "led+resistor" else 0.0, alpha, 0.052)


def fit_curve(v_oc, ma):
    """Fit one line's calibration points: DAC raw voltage (V) and current drawn (mA)."""
    v_oc, i = np.asarray(v_oc, float), np.asarray(ma, float) / 1000.0
    v_jack = v_oc - i * R_OUT
    on = i > 2e-4
    if on.sum() < 3:
        return Curve("open")
    r = float((v_jack[on] * i[on]).sum() / (i[on] ** 2).sum())
    res_r = float(np.sqrt(np.mean((v_jack[on] - r * i[on]) ** 2)))
    X = np.stack([np.ones(on.sum()), np.log(i[on]), i[on]], 1)
    coef = np.linalg.lstsq(X, v_jack[on], rcond=None)[0]
    if coef[2] < 0:                                   # no negative series resistance
        coef = np.append(np.linalg.lstsq(X[:, :2], v_jack[on], rcond=None)[0], 0.0)
    res_d = float(np.sqrt(np.mean((v_jack[on] - X @ coef) ** 2)))
    if coef[1] > 0.005 and res_d < res_r:
        return Curve("diode", float(coef[2]), float(coef[0]), float(coef[1]))
    return Curve("resistor", max(r, 1.0))


class LineLoads:
    """Both lines' load currents in model units, from a fine table (fast and exactly differentiable)."""

    def __init__(self, curves, cap_volts=CAP_VOLTS, n=4097):
        self.curves = list(curves)
        self.cap = cap_volts
        self.dx = cap_volts / (n - 1)
        x = np.arange(n) * self.dx
        self.table = np.stack([c.amps(x) for c in self.curves]) / I_UNIT      # (2, n) model units
        self.seg = np.diff(self.table, axis=1) / self.dx                       # per volt
        self.n = n
        self.outs = None
        self._rows = np.arange(2)[None, :]

    @classmethod
    def from_board(cls, kind="led", r=REF_LOAD_OHMS, **kw):
        return cls([board_curve(kind, r), board_curve(kind, r)], **kw)

    @classmethod
    def from_calibration(cls, path, **kw):
        rows = json.loads(Path(path).read_text())
        v = [r["v_oc"] for r in rows]
        return cls([fit_curve(v, [r["mA_left"] for r in rows]),
                    fit_curve(v, [r["mA_right"] for r in rows])], **kw)

    @classmethod
    def from_spec(cls, spec):
        """'sim-led', 'sim-led+resistor', 'sim-resistor' or 'cal:<calibration json>'."""
        if spec.startswith("cal:"):
            return cls.from_calibration(spec[4:])
        if spec.startswith("sim-"):
            return cls.from_board(spec[4:])
        raise ValueError(f"unknown load {spec!r}")

    def bind(self, topo):
        self.outs = np.array([topo.roles["OUT1"], topo.roles["OUT2"]])
        return self

    def _lookup(self, v_out):
        x = v_out * V_UNIT
        inside = (x > 0.0) & (x < self.cap)
        xc = np.clip(x, 0.0, self.cap)
        k = np.minimum((xc / self.dx).astype(int), self.n - 2)
        return xc, k, inside

    def current(self, v_out):
        """Model-unit currents drawn by the lines, for model-unit node voltages v_out (B, 2)."""
        xc, k, _ = self._lookup(v_out)
        return self.table[self._rows, k] + (xc - k * self.dx) * self.seg[self._rows, k]

    def slope(self, v_out):
        """d(current)/d(v_out), model units; zero where the DAC is at 0 or at its ceiling."""
        _, k, inside = self._lookup(v_out)
        return np.where(inside, self.seg[self._rows, k] * V_UNIT, 0.0)

    def describe(self):
        return "; ".join(f"line {j + 1}: {c.describe()}" for j, c in enumerate(self.curves))
