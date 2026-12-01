"""Listen to the board's two lines through the PC's LINE IN jack while the wave circuit plays.

    python -m hil.listen                  # the board, and the PC's blue LINE IN jack (about 45 s)
    python -m hil.listen --sim            # no hardware: simulated board and simulated line-in

Wiring: an ordinary 3.5 mm male-to-male aux cable from the board's audio jack to
the PC's blue LINE IN jack. Not the green LINE OUT (an output, like the board's)
and not the front headset jack. Tip = line 1 = left channel, ring = line 2 = right.

The wave circuit (W1) plays on the jack in real time, with a command every
second, while the line-in records both lines 48,000 times a second. A line-in
passes only changes (a capacitor in it blocks steady voltage), so everything is
measured from the pulses' edges, where each line crosses halfway between its
local low and high, the same way on the recording and on the circuit's output:
  - line 1's duty: pulse width over period, what sets an LED's brightness;
  - line 2's rate: pulses per second.
The report says whether the real lines carry the circuit's waves (edges matched
in time), how closely their duty and rate follow the circuit's, and whether each
command moved the right line the right way on the real lines (and left the other
alone). Open loop: nothing measured is fed back (`run waves` is the tie).
Results go to logs/listen.txt, logs/listen.json and logs/listen.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil.play import DT, Auto, play  # noqa: E402

COMMAND_EVERY = 1.0                 # seconds between commands
BEFORE = (-0.55, 0.0)               # window before a command (relative to its onset)
AFTER = (0.35, 0.90)                # window after it, once the change has settled
MATCH = 0.004                       # a real edge within 4 ms of a circuit edge counts as the same edge


# ---------------------------------------------------------------- recording

class LineIn:
    """Records two channels from the PC's line-in (needs the sounddevice package)."""

    def __init__(self, hint="line", fs=48000, latency="high", keep_all=True):
        try:
            import sounddevice as sd
        except ImportError:
            raise SystemExit("The sounddevice package is missing: run `run setup` (or py -3 -m pip install sounddevice).")
        self.sd = sd
        apis = sd.query_hostapis()
        pref = {"MME": 0, "Windows WASAPI": 1, "Windows DirectSound": 2}
        cands = []
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] >= 2 and hint.lower() in d["name"].lower():
                cands.append((pref.get(apis[d["hostapi"]]["name"], 3), i, d))
        if not cands:
            seen = "; ".join(f"{d['name']} ({apis[d['hostapi']]['name']})"
                             for d in sd.query_devices() if d["max_input_channels"] > 0) or "none"
            raise SystemExit(f"No input called '{hint}' was found. Inputs seen: {seen}.\n"
                             "Windows lists Line In only while something is plugged into the blue jack.")
        _, self.index, d = sorted(cands, key=lambda c: (c[0], c[1]))[0]
        self.name = f"{d['name']} ({apis[d['hostapi']]['name']})"
        try:
            sd.check_input_settings(device=self.index, channels=2, samplerate=fs)
            self.fs = fs
        except Exception:  # noqa: BLE001 - fall back to the device's own rate
            self.fs = int(d["default_samplerate"])
        self.blocks, self.overflows, self.keep_all = [], 0, keep_all
        self.live = deque()                                  # blocks not yet taken by take()
        self.stream = sd.InputStream(device=self.index, channels=2, samplerate=self.fs, dtype="float32",
                                     latency=latency, callback=self._take)

    def _take(self, indata, frames, time_info, status):
        if status.input_overflow:
            self.overflows += 1
        block = indata.copy()
        if self.keep_all:
            self.blocks.append(block)
        else:
            self.live.append(block)

    def take(self):
        """The blocks recorded since the last call (when made with keep_all=False)."""
        out = []
        while self.live:
            out.append(self.live.popleft().astype(np.float64))
        return out

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()
        return np.concatenate(self.blocks).astype(np.float64) if self.blocks else np.zeros((0, 2))


def simulate_line_in(trace, fs=48000, lead=1.0, tau=(0.015, 0.040), gain=(0.30, -0.25), noise=3e-4, seed=1):
    """A stand-in for the real line-in: the board's 1 ms steps, a capacitor (time constant tau),
    the input's gain (negative: the input inverts), noise and clipping at full scale.
    `lead` seconds of silence come first, as the real recording starts before the lines do."""
    rng = np.random.default_rng(seed)
    per = fs / 1000.0
    n = int(len(trace) * per)
    held = np.asarray(trace)[np.minimum((np.arange(n) / per).astype(int), len(trace) - 1)]
    x = np.vstack([np.zeros((int(lead * fs), 2)), held, np.zeros((int(0.5 * fs), 2))])
    y = np.zeros_like(x)
    for c in range(2):
        a = tau[c] / (tau[c] + 1.0 / fs)                 # first-order high-pass: y[k] = a (y[k-1] + x[k] - x[k-1])
        dx = np.diff(x[:, c], prepend=0.0)
        # y[k] = sum_j a^(k-j+1) dx[j], computed in blocks so the powers of a stay in range
        yc, carry, B = np.zeros(len(dx)), 0.0, 4096
        pw = a ** np.arange(1, B + 1)
        for s0 in range(0, len(dx), B):
            blk = dx[s0:s0 + B]
            n = len(blk)
            conv = np.convolve(blk, pw[:n])[:n]
            yc[s0:s0 + n] = conv + carry * pw[:n]
            carry = yc[s0 + n - 1]
        y[:, c] = gain[c] * yc
    y += rng.normal(0, noise, y.shape)
    return np.clip(y, -1.0, 1.0)


# ---------------------------------------------------------------- analysis

def to_1k(a, fs):
    """Block means at 1 kHz (works for any sample rate)."""
    per = fs / 1000.0
    n_out = int(len(a) / per)
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    at = np.arange(n_out + 1) * per
    out = np.empty((n_out, a.shape[1]))
    for c in range(a.shape[1]):
        out[:, c] = np.diff(np.interp(at, np.arange(len(cs)), cs[:, c])) / per
    return out


def highpass(x, tau, fs=1000.0):
    """First-order high-pass (a capacitor into the input's resistance), time constant tau seconds."""
    a = tau / (tau + 1.0 / fs)
    dx = np.diff(x, prepend=x[0])
    n = len(dx)
    nfft = 1 << (2 * n - 1).bit_length()
    kern = a ** np.arange(1, n + 1)
    return np.fft.irfft(np.fft.rfft(dx, nfft) * np.fft.rfft(kern, nfft), nfft)[:n]


def unhighpass(y, tau, fs=1000.0):
    """Undoes highpass(): gives back the signal, up to a constant and a slow drift."""
    a = tau / (tau + 1.0 / fs)
    y = y - y.mean()
    return np.cumsum(y / a - np.concatenate(([0.0], y[:-1])))


def fit_capacitor(model, real):
    """The line-in's time constant and gain: the tau and g that make g * highpass(model) closest to real."""
    r = real - real.mean()
    best = None
    for tau in np.geomspace(0.003, 3.0, 40):
        h = highpass(model, tau)
        h = h - h.mean()
        g = float(r @ h / (h @ h + 1e-12))
        res = float(np.sum((r - g * h) ** 2) / (np.sum(r ** 2) + 1e-12))
        if best is None or res < best[0]:
            best = (res, float(tau), g)
    res, tau, g = best
    return tau, g, 1.0 - res


def crossings(x, fs=1000.0, block=0.1, reach=2, hyst=0.12):
    """Rising and falling crossing times (s) of x through its local midpoint.

    The midpoint is halfway between the lowest and highest values within `reach`
    blocks of `block` seconds either side, so it follows a line-in's drifting
    baseline. Hysteresis (a fraction of the local swing) ignores noise and steps.
    Done the same way on the circuit's output and on the recording.
    """
    n = len(x)
    nb = int(np.ceil(n / (block * fs)))
    bl = int(block * fs)
    lo = np.array([x[i * bl:(i + 1) * bl].min() for i in range(nb)])
    hi = np.array([x[i * bl:(i + 1) * bl].max() for i in range(nb)])
    lo2 = np.array([lo[max(0, i - reach):i + reach + 1].min() for i in range(nb)])
    hi2 = np.array([hi[max(0, i - reach):i + reach + 1].max() for i in range(nb)])
    mid = np.repeat((lo2 + hi2) / 2, bl)[:n]
    band = np.repeat(hyst * (hi2 - lo2) / 2, bl)[:n]
    rise, fall = [], []
    state = x[0] > mid[0]
    for k in range(1, n):
        if not state and x[k] > mid[k] + band[k]:
            state = True
            j = k
            while j > 0 and x[j - 1] > mid[k]:          # back to where it crossed the midpoint
                j -= 1
            if j > 0:
                rise.append((j - 1 + (mid[k] - x[j - 1]) / (x[j] - x[j - 1])) / fs)
        elif state and x[k] < mid[k] - band[k]:
            state = False
            j = k
            while j > 0 and x[j - 1] < mid[k]:
                j -= 1
            if j > 0:
                fall.append((j - 1 + (x[j - 1] - mid[k]) / (x[j - 1] - x[j])) / fs)
    return np.array(rise), np.array(fall)


def features(rise, fall, a, b):
    """(rate in Hz, duty) from the edges inside [a, b); nan when there are too few edges."""
    r = rise[(rise >= a) & (rise < b)]
    rate = (len(r) - 1) / (r[-1] - r[0]) if len(r) >= 2 and r[-1] > r[0] else np.nan
    widths, periods = [], []
    for r0, r1 in zip(r[:-1], r[1:]):
        f = fall[(fall > r0) & (fall < r1)]
        if len(f) == 1:
            widths.append(f[0] - r0)
            periods.append(r1 - r0)
    duty = float(np.sum(widths) / np.sum(periods)) if widths else np.nan
    return rate, duty


def match(model_t, real_t, tol):
    """For each model edge, the offset to the nearest real edge (nan if none within tol)."""
    if len(real_t) == 0:
        return np.full(len(model_t), np.nan)
    j = np.clip(np.searchsorted(real_t, model_t), 1, len(real_t) - 1)
    near = np.where(np.abs(real_t[j] - model_t) < np.abs(real_t[j - 1] - model_t), real_t[j], real_t[j - 1])
    off = near - model_t
    return np.where(np.abs(off) <= tol, off, np.nan)


def analyze(trace, commands, audio, fs):
    """trace: (T, 2) jack volts, one per ms (sample k is model time (k+1) ms); commands: [(t, cmd)]."""
    trace = np.asarray(trace, dtype=float)
    t_model = (np.arange(len(trace)) + 1) * DT
    rep = dict(fs=fs, seconds_recorded=round(len(audio) / fs, 2))
    clipped = np.mean(np.abs(audio) > 0.98, axis=0)
    rep["clipped_pct"] = [round(float(c) * 100, 2) for c in clipped]
    rep["peak_level_pct"] = [round(float(v) * 100, 1) for v in np.max(np.abs(audio), axis=0)]

    # coarse alignment: cross-correlate the 1 ms changes of the circuit's output and of the recording
    a1k = to_1k(audio, fs)
    dm, da = np.diff(trace, axis=0), np.diff(a1k, axis=0)
    nfft = 1 << (len(dm) + len(da)).bit_length()
    cc = []
    for c in range(2):
        x = np.fft.irfft(np.fft.rfft(da[:, c], nfft) * np.conj(np.fft.rfft(dm[:, c], nfft)), nfft)[:len(da)]
        cc.append(x / (np.linalg.norm(dm[:, c]) * np.linalg.norm(da[:, c]) + 1e-12))
    score = np.abs(cc[0]) + np.abs(cc[1])
    L = int(np.argmax(score[: max(1, len(da) - len(dm) // 2)]))
    rep["edge_correlation"] = [round(float(cc[c][L]), 3) for c in range(2)]
    polarity = [1.0 if cc[c][L] >= 0 else -1.0 for c in range(2)]
    rep["input_inverts"] = [p < 0 for p in polarity]
    lag = (L - 1) * DT                                    # audio time of model time 0, about

    # pulse edges: crossings of each line's local midpoint, on the circuit's output and on the
    # recording (both at 1 kHz, the recording shifted onto the circuit's time axis), then refine the lag
    # The line-in's capacitor is undone first: its time constant and gain are fitted on the
    # whole run, so the recording is turned back into each line's voltage (up to a slow drift).
    lines, restored, caps = [], [], []
    for c in range(2):
        real = polarity[c] * a1k[L:L + len(trace), c]
        tau, g, fit = fit_capacitor(trace[:len(real), c], real)
        caps.append((tau, g, fit))
        back = unhighpass(real, tau) / g if g > 1e-9 else real
        restored.append(back)
        m_rise, m_fall = crossings(trace[:len(real), c])
        r_rise, r_fall = crossings(back)
        lines.append(dict(m_rise=m_rise + DT, m_fall=m_fall + DT, r_rise=r_rise + DT, r_fall=r_fall + DT))
    rep["line_in_time_constant_ms"] = [round(cp[0] * 1000, 1) for cp in caps]
    rep["line_in_fit_quality"] = [round(cp[2], 4) for cp in caps]
    rep["recording_full_scale_volts"] = [round(1.0 / cp[1], 2) if cp[1] > 1e-9 else None for cp in caps]
    offs = np.concatenate([match(ln["m_rise"], ln["r_rise"], 0.008) for ln in lines])
    shift = float(np.nanmedian(offs)) if np.any(~np.isnan(offs)) else 0.0
    for ln in lines:
        ln["r_rise"] = ln["r_rise"] - shift
        ln["r_fall"] = ln["r_fall"] - shift
    rep["lines_reach_the_recording_ms_after_the_circuit"] = round((lag + shift) * 1000, 1)

    matched, jitter = [], []
    for ln in lines:
        o = np.concatenate([match(ln["m_rise"], ln["r_rise"], MATCH), match(ln["m_fall"], ln["r_fall"], MATCH)])
        matched.append(round(float(np.mean(~np.isnan(o))) * 100, 1) if len(o) else 0.0)
        jitter.append(round(float(np.nanstd(o)) * 1000, 2) if np.any(~np.isnan(o)) else None)
    rep["circuit_edges_found_on_the_real_line_pct"] = matched
    rep["edge_timing_spread_ms"] = jitter
    rep["edges_per_second_circuit"] = [round(len(ln["m_rise"]) / (len(trace) * DT), 1) for ln in lines]

    # features per command window, on the circuit's output and on the real lines
    rows = []
    for t, cmd in commands:
        if t + AFTER[1] > len(trace) * DT:
            continue
        row = dict(t=t, cmd=cmd, line=0 if cmd[0] == "0" else 1, way=1 if cmd[1] == "1" else -1)
        for src in ("m", "r"):
            for name, (a, b) in (("pre", BEFORE), ("post", AFTER)):
                rate2, _ = features(lines[1][f"{src}_rise"], lines[1][f"{src}_fall"], t + a, t + b)
                _, duty1 = features(lines[0][f"{src}_rise"], lines[0][f"{src}_fall"], t + a, t + b)
                row[f"{src}_{name}_duty1"], row[f"{src}_{name}_rate2"] = duty1, rate2
        rows.append(row)

    def right_way(src, line):
        sel = [r for r in rows if r["line"] == line]
        if line == 0:
            d = [r["way"] * (r[f"{src}_post_duty1"] - r[f"{src}_pre_duty1"]) for r in sel]
            other = [abs(r[f"{src}_post_rate2"] / r[f"{src}_pre_rate2"] - 1) for r in sel]
        else:
            d = [r["way"] * (r[f"{src}_post_rate2"] / r[f"{src}_pre_rate2"] - 1) for r in sel]
            other = [abs(r[f"{src}_post_duty1"] - r[f"{src}_pre_duty1"]) for r in sel]
        d = np.array([x for x in d if np.isfinite(x)])
        other = np.array([x for x in other if np.isfinite(x)])
        return (len(d), round(float(np.mean(d > 0)) * 100, 1) if len(d) else None,
                round(float(np.median(d)) * 100, 2) if len(d) else None,
                round(float(np.percentile(other, 95)) * 100, 2) if len(other) else None)

    for src, label in (("r", "real"), ("m", "circuit")):
        n1, w1, m1, o1 = right_way(src, 0)
        n2, w2, m2, o2 = right_way(src, 1)
        rep[f"{label}_line1"] = dict(commands=n1, right_way_pct=w1, median_duty_change_points=m1,
                                     other_line_rate_change_p95_pct=o1)
        rep[f"{label}_line2"] = dict(commands=n2, right_way_pct=w2, median_rate_change_pct=m2,
                                     other_line_duty_change_p95_points=o2)

    dd, dr = [], []
    for r in rows:
        for w in ("pre", "post"):
            dd.append(abs(r[f"r_{w}_duty1"] - r[f"m_{w}_duty1"]))
            dr.append(abs(r[f"r_{w}_rate2"] / r[f"m_{w}_rate2"] - 1))
    dd = np.array([x for x in dd if np.isfinite(x)])
    dr = np.array([x for x in dr if np.isfinite(x)])
    rep["real_vs_circuit"] = dict(
        windows=int(len(dd)),
        line1_duty_difference_points_median=round(float(np.median(dd)) * 100, 2) if len(dd) else None,
        line1_duty_difference_points_p95=round(float(np.percentile(dd, 95)) * 100, 2) if len(dd) else None,
        line2_rate_difference_pct_median=round(float(np.median(dr)) * 100, 2) if len(dr) else None,
        line2_rate_difference_pct_p95=round(float(np.percentile(dr, 95)) * 100, 2) if len(dr) else None)

    extras = dict(lines=lines, rows=rows, restored=restored, trace=trace, t_model=t_model, shift=shift)
    return rep, extras


# ---------------------------------------------------------------- report

def verdict(rep):
    lines = []
    found = rep["circuit_edges_found_on_the_real_line_pct"]
    ok_signal = min(found) >= 90
    lines.append(f"{'PASS' if ok_signal else 'FAIL'}  the real lines carry the circuit's waves: "
                 f"{found[0]}% and {found[1]}% of its pulse edges found on lines 1 and 2, within 4 ms")
    rvc = rep["real_vs_circuit"]
    if rvc["windows"]:
        d95, r95 = rvc["line1_duty_difference_points_p95"], rvc["line2_rate_difference_pct_p95"]
        ok_close = d95 is not None and r95 is not None and d95 <= 2.0 and r95 <= 3.0
        lines.append(f"{'PASS' if ok_close else 'FAIL'}  real duty and rate follow the circuit's: line 1 duty within "
                     f"{rvc['line1_duty_difference_points_median']} points (95%: {rvc['line1_duty_difference_points_p95']}), "
                     f"line 2 rate within {rvc['line2_rate_difference_pct_median']}% (95%: {rvc['line2_rate_difference_pct_p95']}%)")
    r1, r2 = rep["real_line1"], rep["real_line2"]
    ok_dir = all(x is not None and x >= 95 for x in (r1["right_way_pct"], r2["right_way_pct"]))
    lines.append(f"{'PASS' if ok_dir else 'FAIL'}  commands move the right real line the right way: line 1 "
                 f"{r1['right_way_pct']}% of {r1['commands']} (median {r1['median_duty_change_points']} duty points), "
                 f"line 2 {r2['right_way_pct']}% of {r2['commands']} (median {r2['median_rate_change_pct']}% rate)")
    lines.append(f"      other line meanwhile, 95% of the time within: {r1['other_line_rate_change_p95_pct']}% rate "
                 f"(line 1 commands), {r2['other_line_duty_change_p95_points']} duty points (line 2 commands)")
    if max(rep["peak_level_pct"]) < 0.5:
        lines.append("NOTE  the recording is nearly silent: check the cable runs from the board's jack to the blue "
                     "LINE IN, that Line In isn't muted, and that Windows lets desktop apps use the microphone "
                     "(Settings, Privacy, Microphone).")
    if max(rep["clipped_pct"]) > 1:
        lines.append(f"NOTE  the recording clipped ({rep['clipped_pct']}% of samples): turn Line In's level down "
                     "in Windows' Sound settings. Edges still count, so the results above stand.")
    return lines


def figure(rep, ex, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, GRID = "#2b2b2b", "#e6e6e6"
    REAL, CIRC = "#1f6feb", "#8c8c8c"            # recorded line, circuit's own output
    lines, trace = ex["lines"], ex["trace"]
    t = ex["t_model"]
    fig, axs = plt.subplots(4, 1, figsize=(10, 9.5), constrained_layout=True)
    # close-ups: 1.5 s around the middle
    mid = len(trace) * DT / 2
    for c, ax in enumerate(axs[:2]):
        back = ex["restored"][c]
        n = min(len(back), len(trace))
        s2 = (t[:n] >= mid) & (t[:n] < mid + 1.5)
        real = back[:n][s2]
        lo_m, hi_m = np.percentile(trace[:n][s2, c], [2, 98])
        lo_r, hi_r = np.percentile(real, [2, 98])
        real = lo_m + (real - lo_r)          # the line-in loses the steady level: line up the lows
        ax.plot(t[:n][s2], trace[:n][s2, c], color=CIRC, lw=2, label="circuit's output (volts)")
        ax.plot(t[:n][s2] + ex["shift"], real, color=REAL, lw=1.2,
                label=f"recorded on LINE IN, capacitor undone ({rep['line_in_time_constant_ms'][c]} ms)")
        ax.set_title(f"Line {c + 1}, 1.5 s close-up", loc="left", color=INK, fontsize=11)
        ax.set_ylabel("volts", color=INK)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    # duty and rate through the run, in 0.5 s windows
    starts = np.arange(0.0, len(trace) * DT - 0.5, 0.1)
    for ax, (c, which, label, scale) in zip(axs[2:], ((0, 1, "Line 1 duty (%)", 100), (1, 0, "Line 2 rate (Hz)", 1))):
        for src, color, name, lw in (("m", CIRC, "circuit", 2), ("r", REAL, "real line", 1.2)):
            vals = [features(lines[c][f"{src}_rise"], lines[c][f"{src}_fall"], a, a + 0.5)[which] * scale
                    for a in starts]
            ax.plot(starts + 0.25, vals, color=color, lw=lw, label=name)
        for r in ex["rows"]:
            if r["line"] == c:
                ax.axvline(r["t"], color=GRID, lw=1, zorder=0)
                ax.text(r["t"], 1.0, r["cmd"], transform=ax.get_xaxis_transform(), fontsize=7, color=INK,
                        ha="center", va="bottom")
        ax.set_ylabel(label, color=INK)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    axs[3].set_xlabel("seconds (circuit time); thin lines mark that line's commands", color=INK)
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/w1_final.npz")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--device", default="line", help="part of the input's name in Windows (default: line)")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--sim", action="store_true", help="simulated board and line-in")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    f = np.load(ROOT / args.run)
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}
    rng = np.random.default_rng(args.seed)
    auto = Auto(rng, every=COMMAND_EVERY)
    auto.next_t = 2.0
    trace = []
    quiet = lambda *a, **k: None  # noqa: E731
    if args.sim:
        from hil.board_sim import SimBoard, SimLink
        link, where, rec = SimLink(SimBoard(load="resistor")), "the simulated board", None
        print("Simulated run: board, line-in and timing are all simulated.")
    else:
        from hil import protocol as P
        from hil.link import SerialLink
        rec = LineIn(args.device)
        link = SerialLink(args.port)
        where = link.port
        answered = 0
        for k in range(5):
            try:
                P.parse_reply(link.exchange(P.step_frame(250 + k, 0.0, 0.0)))
                answered += 1
            except (TimeoutError, ValueError):
                link.resync()
        if answered == 0:
            link.close()
            print(f"The board on {where} isn't answering: it loses its design when unplugged. Run prog, then try again.")
            return 2
        print(f"Recording {rec.name} at {rec.fs} Hz; the board is on {where}.")
        rec.start()
        time.sleep(0.5)
    print(f"Playing the wave circuit for {args.seconds:.0f} s with a command every {COMMAND_EVERY:.0f} s...")
    run = play(link, p, seconds=args.seconds, auto=auto, keys=None, trace=trace, realtime=not args.sim, out=quiet)
    link.close()
    if args.sim:
        audio, fs, device, overflows = simulate_line_in(trace), 48000, "simulated line-in", 0
    else:
        time.sleep(0.5)
        audio, fs, device, overflows = rec.stop(), rec.fs, rec.name, rec.overflows
    if len(audio) < fs:
        raise SystemExit("Nothing was recorded from the line-in.")
    rep, ex = analyze(trace, run["commands"], audio, fs)
    rep = dict(run=args.run, board=str(where), device=device, recording_gaps=overflows,
               frames_per_s=run["frames_per_s"], worst_lag_ms=run["worst_lag_ms"], **rep)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "listen.json").write_text(json.dumps(rep, indent=2))
    text = [f"Listened to {args.run} on {where} through {device}, {rep['seconds_recorded']} s at {fs} Hz.",
            f"Frames: {run['frames_per_s']} a second; worst lag behind the clock {run['worst_lag_ms']} ms; "
            f"recording gaps: {overflows}.",
            f"The recording's full scale is about {rep['recording_full_scale_volts']} volts; peak level "
            f"{rep['peak_level_pct']}% of full scale; edges reach it {rep['lines_reach_the_recording_ms_after_the_circuit']} ms "
            f"after the circuit makes them, spread {rep['edge_timing_spread_ms']} ms.", ""]
    text += verdict(rep)
    try:
        figure(rep, ex, ROOT / "logs" / "listen.png")
        text += ["", "Picture: logs/listen.png"]
    except Exception as e:  # noqa: BLE001 - the numbers matter more than the picture
        text += ["", f"(no picture: {e})"]
    print("\n".join(text))
    (ROOT / "logs" / "listen.txt").write_text("\n".join(text) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
