"""A simulated ULX3S bridge that speaks the same byte protocol as the real one.

It models what sits on each real line: the DAC as a voltage source behind
75 ohms, then a load (a resistor, a red LED, or both in series). The ADC
reads the voltage at the jack, with noise and 12-bit steps. Replies carry the
averages from the step that just ended, so the loop has the same one-step
delay as the hardware.
"""
from __future__ import annotations

import math

import numpy as np

from hil import protocol as P

R_OUT = 75.0


def led_current(v, i_ref=0.010, v_ref=1.9, nvt=0.052):
    """A red LED: about 10 mA at 1.9 V, current rising e-fold every 52 mV."""
    return i_ref * math.exp((v - v_ref) / nvt) if v > 0 else 0.0


class Load:
    def __init__(self, kind="resistor", r=220.0):
        self.kind, self.r = kind, r

    def jack_voltage(self, v_oc):
        """Voltage at the jack for an open-circuit DAC voltage v_oc."""
        if v_oc <= 0:
            return 0.0
        if self.kind == "resistor":
            return v_oc * self.r / (self.r + R_OUT)
        r_series = R_OUT + (self.r if self.kind == "led+resistor" else 0.0)
        lo, hi = 0.0, v_oc                       # LED voltage, by bisection
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (v_oc - mid) / r_series > led_current(mid):
                lo = mid
            else:
                hi = mid
        v_led = 0.5 * (lo + hi)
        i = led_current(v_led)
        return v_oc - i * R_OUT                   # the jack sits after the 75 ohms


class SimBoard:
    def __init__(self, load="resistor", r=220.0, noise_codes=0.5, seed=0):
        self.loads = [Load(load, r), Load(load, r)]
        self.cap = 12
        self.targets = [0, 0]
        self.rng = np.random.default_rng(seed)
        self.noise = noise_codes
        self.samples = 150                         # ADC samples per line per 1 ms step

    def _measure(self, side):
        v_oc = min(P.target_to_volts(self.targets[side]), self.cap * P.V_PER_CODE)
        v = self.loads[side].jack_voltage(v_oc)
        codes = v / P.ADC_VREF * P.ADC_MAX + self.rng.normal(0, self.noise, self.samples)
        codes = np.clip(np.round(codes), 0, P.ADC_MAX)
        return float(codes.mean())

    def handle(self, frame):
        if frame[0] == P.CONFIG:
            self.cap = frame[1] & 0x0F
            return None
        if frame[0] != P.STEP or P.checksum(frame[1:7]) != frame[7]:
            return None
        seq = frame[1]
        means = [self._measure(0), self._measure(1)]       # the window that just ended
        self.targets = [(frame[2] << 8) | frame[3], (frame[4] << 8) | frame[5]]
        ml, mr = (int(round(m * 16)) for m in means)
        body = [seq, ml >> 8, ml & 0xFF, mr >> 8, mr & 0xFF, self.cap & 0x0F]
        return bytes([P.REPLY] + body + [P.checksum(body)])


class SimLink:
    """Same interface as SerialLink, talking to a SimBoard."""

    def __init__(self, board):
        self.board = board
        self.waiting = 0

    def send(self, frame):
        if self.board.handle(frame) is not None:
            self.waiting += 8

    def drain(self):
        n, self.waiting = self.waiting, 0
        return n

    def exchange(self, frame):
        return self.board.handle(frame)

    def resync(self):
        pass

    def close(self):
        pass
