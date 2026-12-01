"""Online-adaptive continuous-time stroke hand for the W1 hybrid circuit (sim & real ULX3S board).

Steers arbitrary multi-stroke artistic curves (pen-up travel, sharp-corner stops, expressive curve
following) through the real W1 circuit -> ULX3S FPGA DAC -> real wires -> PC Blue LINE IN loop.

Key upgrades over hil/draw.py's hardcoded PenHolder:
  1. General artistic curves: follows arbitrary sequences of smooth Catmull-Rom strokes with
     physical pen-up travel and re-centering between strokes (zero cursor teleportation).
  2. Online adaptation: maintains a persistent fast-weight step-response model (AdaptiveStepModel)
     that starts from a neutral prior (1.0 step/cmd, no hardcoded STEP_TABLE) and adapts live
     from actual measured LINE-IN deltas after each command settles, saved atomically to disk.
  3. Expressive calligraphic rendering: turns the recorded physical trajectory (including real
     circuit velocity/inertia) into high-resolution ink-on-paper artwork, plus a 0-100 gridded
     vision canvas for LFM3-Omni-2B's eyes.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hil.draw import (  # noqa: E402
    CALIBRATE,
    DUTY_STEP,
    MEASURE_EVERY,
    MEMORIES,
    RATE_STEP,
    LineInFeed,
    LineTracker,
    SimFeed,
    _answers,
    serve,
)
from hil.play import play  # noqa: E402

CANVAS_PX = 600.0          # 600x600 px circuit canvas: [-300, +300] maps to [0, 100] art coords
DEFAULT_U = 32.0           # px/s per command step away from zero (smooth calligraphic flow)
DECIDE_EVERY = 0.32        # minimum seconds between circuit commands


# ---------------------------------------------------------------- coordinate & curve utilities

def art_to_circuit(pts_uv) -> np.ndarray:
    """Convert normalized art coordinates (u, v) in [0, 100] (v down) -> circuit (x, y) (y up)."""
    arr = np.asarray(pts_uv, dtype=float).reshape(-1, 2)
    scale = CANVAS_PX / 100.0
    x = (arr[:, 0] - 50.0) * scale
    y = (50.0 - arr[:, 1]) * scale
    return np.stack([x, y], axis=1)


def circuit_to_art(pts_xy) -> np.ndarray:
    """Convert circuit (x, y) (y up) -> normalized art coordinates (u, v) in [0, 100] (v down)."""
    arr = np.asarray(pts_xy, dtype=float).reshape(-1, 2)
    scale = CANVAS_PX / 100.0
    u = 50.0 + arr[:, 0] / scale
    v = 50.0 - arr[:, 1] / scale
    return np.stack([u, v], axis=1)


def _catmull_rom_segment(p0, p1, p2, p3, n_sub: int = 16, alpha: float = 0.5) -> np.ndarray:
    """Centripetal Catmull-Rom spline between p1 and p2 (never loops/cusps)."""
    def tj(ti, a, b):
        d = float(np.hypot(*(b - a)))
        return ti + max(d, 1e-4) ** alpha

    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    ts = np.linspace(t1, t2, n_sub, endpoint=False)[:, None]

    A1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
    A2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
    A3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3
    B1 = (t2 - ts) / (t2 - t0) * A1 + (ts - t0) / (t2 - t0) * A2
    B2 = (t3 - ts) / (t3 - t1) * A2 + (ts - t1) / (t3 - t1) * A3
    C = (t2 - ts) / (t2 - t1) * B1 + (ts - t1) / (t2 - t1) * B2
    return C


def sample_smooth_curve(ctrl_pts: np.ndarray, closed: bool = False, sharp_indices: list[int] | None = None,
                        step_px: float = 4.0) -> tuple[np.ndarray, list[int]]:
    """Turn control points into a densely & uniformly sampled polyline + sharp corner indices.

    If sharp_indices are provided, the curve breaks C1 continuity at those vertices so corners
    (like pointed cat ears) remain crisp while intermediate spans flow smoothly.
    """
    pts = np.asarray(ctrl_pts, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return pts.copy(), []
    if len(pts) == 2:
        dist = float(np.hypot(*(pts[1] - pts[0])))
        n = max(2, int(round(dist / step_px)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return (1 - t) * pts[0] + t * pts[1], []

    sharp_set = set(sharp_indices or [])
    if closed:
        pts_ext = np.vstack([pts, pts[0:1]])
    else:
        pts_ext = pts

    # Split into C1-smooth sub-chains at sharp vertices
    splits = [0] + sorted(i for i in sharp_set if 0 < i < len(pts_ext) - 1) + [len(pts_ext) - 1]
    raw_chunks = []
    corner_positions = []
    for a, b in zip(splits[:-1], splits[1:]):
        sub = pts_ext[a:b + 1]
        if len(sub) == 2:
            dist = float(np.hypot(*(sub[1] - sub[0])))
            n = max(4, int(round(dist / (step_px * 0.5))) + 1)
            t = np.linspace(0.0, 1.0, n)[:, None]
            seg = (1 - t) * sub[0] + t * sub[1]
        else:
            # Phantom endpoints by linear extrapolation (or wrap if full closed curve without breaks)
            if closed and len(splits) == 2:
                p_list = list(sub)
                p_prev = pts[-1]
                p_next = pts[1]
                padded = [p_prev] + p_list + [p_next]
            else:
                p_prev = 2 * sub[0] - sub[1]
                p_next = 2 * sub[-1] - sub[-2]
                padded = [p_prev] + list(sub) + [p_next]
            segs = []
            for k in range(len(sub) - 1):
                segs.append(_catmull_rom_segment(padded[k], padded[k + 1], padded[k + 2], padded[k + 3], n_sub=20))
            segs.append(sub[-1:])
            seg = np.vstack(segs)
        if raw_chunks:
            corner_positions.append(seg[0].copy())
            raw_chunks.append(seg[1:])
        else:
            raw_chunks.append(seg)

    dense = np.vstack(raw_chunks)
    # Uniform arc-length resample
    diffs = np.diff(dense, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-3:
        return dense[:1], []
    n_out = max(3, int(round(total / step_px)) + 1)
    s_new = np.linspace(0.0, total, n_out)
    out = np.stack([np.interp(s_new, cum, dense[:, 0]), np.interp(s_new, cum, dense[:, 1])], axis=1)

    # Locate sharp corner indices in resampled polyline (explicit + auto-detected > 65 deg turns)
    sharp_out = set()
    for cp in corner_positions:
        idx = int(np.argmin(np.hypot(out[:, 0] - cp[0], out[:, 1] - cp[1])))
        if 2 < idx < len(out) - 3:
            sharp_out.add(idx)

    # Auto-detect acute bends over a ~16 px chord
    win = max(2, int(round(16.0 / step_px)))
    for i in range(win, len(out) - win):
        v1 = out[i] - out[i - win]
        v2 = out[i + win] - out[i]
        n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if n1 > 1e-3 and n2 > 1e-3:
            cos_a = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
            if math.degrees(math.acos(cos_a)) > 72.0:
                if not any(abs(i - j) < win * 2 for j in sharp_out):
                    sharp_out.add(i)

    return out, sorted(sharp_out)


@dataclass
class StrokeSpec:
    name: str
    points_uv: list[list[float]]            # control points in [0, 100] x [0, 100]
    weight: float = 1.0                     # artistic brush thickness multiplier (0.4 .. 1.8)
    closed: bool = False
    sharp: list[int] = field(default_factory=list)
    opacity: float = 0.92                   # ink darkness (0.3 .. 1.0)
    category: str = "body"                  # "body" or "detail" (for 2-stage visual closing)

    def to_circuit_stroke(self) -> "CircuitStroke":
        xy = art_to_circuit(self.points_uv)
        poly, sharp_idx = sample_smooth_curve(xy, closed=self.closed, sharp_indices=self.sharp, step_px=4.0)
        diffs = np.diff(poly, axis=0)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        return CircuitStroke(
            name=self.name,
            points=poly,
            arc=arc,
            sharp_idx=sharp_idx,
            weight=float(self.weight),
            opacity=float(self.opacity),
            closed=bool(self.closed),
            category=self.category,
        )


@dataclass
class CircuitStroke:
    name: str
    points: np.ndarray                      # [N, 2] circuit px
    arc: np.ndarray                         # [N] cumulative arc length px
    sharp_idx: list[int]                    # indices where the hand should pause/re-zero
    weight: float = 1.0
    opacity: float = 0.92
    closed: bool = False
    category: str = "body"


# ---------------------------------------------------------------- online-adaptive fast-weight step model

class AdaptiveStepModel:
    """Online-adaptive fast-weight model of how far each circuit command moves a line.

    Starts from a neutral prior (1.0 step per command, NO hardcoded STEP_TABLE) and adapts
    online via a delta rule every time a sent command settles on the real measured lines.
    Supports atomic crash-proof save/reload so learned board physics survives reboots.
    """

    KNOTS = (-2.0, 0.0, 2.0)

    def __init__(self, lr: float = 0.28, prior: float = 1.0):
        self.lr = lr
        self.weights = {
            (axis, way): np.full(len(self.KNOTS), prior, dtype=float)
            for axis in (0, 1) for way in (-1, +1)
        }
        self.updates = 0
        self.history = []

    def predict(self, axis: int, way: int, level: float) -> float:
        w = self.weights[(axis, way)]
        return float(np.interp(level, self.KNOTS, w))

    def observe(self, axis: int, way: int, level_before: float, delta_signed: float):
        """Online delta-rule update from actual measured line response."""
        obs = delta_signed * way
        if not (0.25 <= obs <= 2.4):
            return
        w = self.weights[(axis, way)]
        pred = float(np.interp(level_before, self.KNOTS, w))
        err = obs - pred
        # Linear interpolation basis weights for the 3 knots
        ks = np.array(self.KNOTS)
        if level_before <= ks[0]:
            phi = np.array([1.0, 0.0, 0.0])
        elif level_before >= ks[-1]:
            phi = np.array([0.0, 0.0, 1.0])
        elif level_before < ks[1]:
            a = (level_before - ks[0]) / (ks[1] - ks[0])
            phi = np.array([1.0 - a, a, 0.0])
        else:
            a = (level_before - ks[1]) / (ks[2] - ks[1])
            phi = np.array([0.0, 1.0 - a, a])
        w[:] = np.clip(w + self.lr * err * phi, 0.35, 2.2)
        self.updates += 1
        self.history.append(dict(axis=axis, way=way, level=round(level_before, 2),
                                 pred=round(pred, 3), obs=round(obs, 3)))

    def to_dict(self) -> dict:
        return {
            "knots": list(self.KNOTS),
            "updates": self.updates,
            "weights": {f"{a}_{w}": [round(float(x), 4) for x in vals] for (a, w), vals in self.weights.items()},
        }

    def save_atomic(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        data = json.dumps(self.to_dict(), indent=2)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path, lr: float = 0.28) -> "AdaptiveStepModel":
        m = cls(lr=lr)
        path = Path(path)
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            for k, vals in d.get("weights", {}).items():
                a, w = map(int, k.split("_"))
                m.weights[(a, w)] = np.array(vals, dtype=float)
            m.updates = int(d.get("updates", 0))
        return m


# ---------------------------------------------------------------- adaptive multi-stroke hand

class AdaptiveStrokeHand:
    """Drives the W1 circuit (sim or real board) through arbitrary multi-stroke artwork.

    Plugs directly into hil.play.play(..., auto=hand).
    """

    LIMIT = 2.2
    SEEN = ((0.11, 0.45), (0.13, 0.57))

    def __init__(self, feed, tracker: LineTracker, strokes: list[CircuitStroke], state: dict,
                 step_model: AdaptiveStepModel | None = None, latency: float = 0.0,
                 U: float = DEFAULT_U, start_pos: np.ndarray | None = None):
        self.feed, self.tracker, self.state = feed, tracker, state
        self.strokes = list(strokes)
        self.step_model = step_model if step_model is not None else AdaptiveStepModel()
        self.U = float(U)
        self.latency = float(latency)
        self.seen = [(a + latency, b + latency) for a, b in self.SEEN]

        self.phase = "calibrate"
        self.p = np.zeros(2) if start_pos is None else np.array(start_pos, dtype=float)
        self.v = np.zeros(2)
        self.L = np.zeros(2)
        self.zero = np.zeros(2)
        self.target = np.zeros(2)
        self.rest, self.cal = None, []
        self.duty = self.rate = None

        self.last_measure = 0.0
        self.last_cmd = -1.0
        self.last_axis = 1
        self.pending = []           # (t_cmd, axis, signed_delta)
        self.obs_queue = []         # (t_cmd, axis, way, L_before, had_overlap)
        self.axis_last = [(-9.0, 0), (-9.0, 0)]

        self.stroke_idx = -1
        self.stroke: CircuitStroke | None = None
        self.s_idx = 0
        self.stopped_corners = set()
        self.since = 0.0
        self.stroke_t0 = 0.0
        self.cmds_at_start = 0
        self.rezeros = 0
        self.finished = False
        self.problem = None

        # Records: (t, x, y, vx, vy, down, stroke_idx, duty, rate)
        self.records: list[tuple] = []
        self.sent: list[tuple] = []
        self.results: list[dict] = []

        # Publish planned targets to live browser page
        with self.state["lock"]:
            for st in self.strokes:
                self.state["targets"].append(dict(name=st.name, path=st.points.round(1).tolist()))

    def _levels(self) -> np.ndarray:
        d0, r0 = self.rest
        return np.array([(self.duty - d0) / DUTY_STEP, math.log(self.rate / r0) / RATE_STEP])

    def _predicted(self, now: float) -> np.ndarray:
        L = self.L.copy()
        for t, axis, delta in self.pending:
            a, b = self.seen[axis]
            L[axis] += delta * float(np.clip(1.0 - (now - t - a) / (b - a), 0.0, 1.0))
        return L

    def _rested(self, now: float, ref: np.ndarray, tol: float = 0.72) -> bool:
        quiet = all(now - t > self.seen[axis][1] for t, axis, _ in self.pending)
        if quiet and np.all(np.abs(self.L - ref) < tol):
            self.zero = self.L.copy()
            self.v = np.zeros(2)
            self.rezeros += 1
            return True
        return False

    def _advance_stroke(self, now: float):
        self.stroke_idx += 1
        if self.stroke_idx >= len(self.strokes):
            self.phase = "finished"
            self.finished = True
            return
        self.stroke = self.strokes[self.stroke_idx]
        self.s_idx = 0
        self.stopped_corners = set()
        self.since = now
        self.cmds_at_start = len(self.sent)
        # Re-center if memory drifted away from 0 so we have full headroom
        if np.any(np.abs(self.L) > 0.85):
            self.phase = "recenter"
        else:
            dist = float(np.hypot(*(self.stroke.points[0] - self.p)))
            if dist <= 12.0:
                self.phase = "stop_start"
            else:
                self.phase = "travel"

    def _finish_current_stroke(self, now: float):
        st = self.stroke
        k = self.stroke_idx
        pts = np.array([(x, y) for _, x, y, _, _, d, si, _, _ in self.records if si == k and d])
        mean_err = max_err = float("nan")
        if len(pts) > 1 and st is not None:
            # Point-to-curve distance
            dmat = np.hypot(pts[:, None, 0] - st.points[None, :, 0], pts[:, None, 1] - st.points[None, :, 1])
            errs = dmat.min(axis=1)
            mean_err, max_err = float(errs.mean()), float(errs.max())
        self.results.append(dict(
            stroke=st.name if st else str(k),
            category=st.category if st else "body",
            seconds=round(now - self.stroke_t0, 2),
            commands=len(self.sent) - self.cmds_at_start,
            points=len(pts),
            mean_err_px=round(mean_err, 1) if np.isfinite(mean_err) else None,
            max_err_px=round(max_err, 1) if np.isfinite(max_err) else None,
        ))
        self._advance_stroke(now)

    def _update_online_model(self, now: float):
        """Observe completed commands and update AdaptiveStepModel online."""
        keep = []
        for item in self.obs_queue:
            t_cmd, axis, way, L_before, overlap = item
            if now >= t_cmd + self.seen[axis][1] + 0.04:
                if not overlap:
                    self.step_model.observe(axis, way, L_before, self.L[axis] - L_before)
            else:
                keep.append(item)
        self.obs_queue = keep

    def _steer(self, now: float):
        st = self.stroke
        if self.phase == "recenter":
            self.target = np.zeros(2)
            if self._rested(now, np.zeros(2), tol=0.75) or now - self.since > 4.5:
                self.zero = self.L.copy()
                self.since = now
                dist = float(np.hypot(*(st.points[0] - self.p)))
                self.phase = "stop_start" if dist <= 12.0 else "travel"

        elif self.phase == "travel":
            goal = st.points[0]
            diff = goal - self.p
            dist = float(np.hypot(*diff))
            is_detail = (st.category == "detail" or float(st.arc[-1]) < 95.0)
            # Anticipate stopping distance (~0.42 s coast)
            speed = float(np.hypot(*self.v))
            stop_dist = max(7.0 if is_detail else 10.0, speed * (0.40 + self.latency))
            if dist <= stop_dist or now - self.since > 14.0:
                self.phase = "stop_start"
                self.since = now
                self.target = self.zero.copy()
            else:
                v_max = 1.65 * self.U if is_detail else 2.0 * self.U
                v_mag = min(v_max, max(0.75 * self.U, dist * 1.35))
                vel = v_mag * diff / max(dist, 1e-3)
                self.target = np.clip(self.zero + vel / self.U, -self.LIMIT, self.LIMIT)

        elif self.phase == "stop_start":
            self.target = self.zero.copy()
            if self._rested(now, self.zero, tol=0.72) or now - self.since > 3.2:
                self.zero = self.L.copy()
                self.v = np.zeros(2)
                is_detail = (st.category == "detail" or float(st.arc[-1]) < 95.0)
                retry_tol = 16.0 if is_detail else 24.0
                dist = float(np.hypot(*(st.points[0] - self.p)))
                if dist > retry_tol and (len(self.sent) - self.cmds_at_start) < 12:
                    self.phase = "travel"
                    self.since = now
                else:
                    self.phase = "draw"
                    self.stroke_t0 = now
                    self.since = now

        elif self.phase == "corner_stop":
            self.target = self.zero.copy()
            if self._rested(now, self.zero, tol=0.72) or now - self.since > 2.6:
                self.zero = self.L.copy()
                self.v = np.zeros(2)
                self.phase = "draw"
                self.since = now

        elif self.phase == "draw":
            pts = st.points
            n = len(pts)
            # Advance monotonic progress index in local forward window
            win_hi = min(n, self.s_idx + 28)
            sub = pts[self.s_idx:win_hi]
            dists = np.hypot(sub[:, 0] - self.p[0], sub[:, 1] - self.p[1])
            local_best = int(np.argmin(dists))
            self.s_idx = min(n - 1, self.s_idx + local_best)

            rem_arc = float(st.arc[-1] - st.arc[self.s_idx])
            dist_end = float(np.hypot(*(pts[-1] - self.p)))
            elapsed = now - self.stroke_t0
            max_dur = max(8.0, float(st.arc[-1]) / (0.35 * self.U) + 6.0)

            # End-of-stroke check
            if (self.s_idx >= n - 2 and dist_end <= 14.0) or (rem_arc <= 10.0 and dist_end <= 16.0) or elapsed > max_dur:
                self._finish_current_stroke(now)
                return

            # Upcoming sharp corner check (pause & re-zero early enough for circuit lag)
            for ci in st.sharp_idx:
                if ci not in self.stopped_corners and self.s_idx <= ci:
                    d_corner = float(st.arc[ci] - st.arc[self.s_idx])
                    speed = float(np.hypot(*self.v))
                    brake = max(14.0, speed * (0.58 + self.latency))
                    if d_corner <= brake:
                        self.stopped_corners.add(ci)
                        self.s_idx = max(self.s_idx, ci)
                        self.phase = "corner_stop"
                        self.since = now
                        self.target = self.zero.copy()
                        return
                    break

            # Pure-pursuit lookahead matched to W1 circuit's ~0.55 s phase lag
            is_short = (float(st.arc[-1]) < 95.0 or st.category == "detail")
            speed = float(np.hypot(*self.v))
            min_look = 15.0 if is_short else 28.0
            max_look = 36.0 if is_short else 68.0
            look_d = float(np.clip(min_look + (0.52 + self.latency) * speed, min_look, max_look))
            target_arc = min(float(st.arc[-1]), float(st.arc[self.s_idx]) + look_d)
            # Don't look past an upcoming unvisited sharp corner
            for ci in st.sharp_idx:
                if ci not in self.stopped_corners and ci > self.s_idx:
                    target_arc = min(target_arc, float(st.arc[ci]))
                    break
            j = int(np.searchsorted(st.arc, target_arc))
            j = min(n - 1, max(self.s_idx + 1, j))
            aim = pts[j]

            to_aim = aim - self.p
            d_aim = float(np.hypot(*to_aim))
            if d_aim < 1e-3:
                vel = np.zeros(2)
            else:
                desired_speed = (1.10 if is_short else 1.75) * self.U
                if rem_arc < 50.0:
                    desired_speed = min(desired_speed, max(0.70 * self.U, rem_arc * 1.25))
                vel = desired_speed * (to_aim / d_aim)
            self.target = np.clip(self.zero + vel / self.U, -self.LIMIT, self.LIMIT)

    def poll(self, now: float) -> list[str]:
        if now - self.last_measure >= MEASURE_EVERY:
            dt = now - self.last_measure
            self.last_measure = now
            self.feed.update(self.tracker)
            m = self.tracker.measure()
            if m is not None:
                self.duty, self.rate = m
            if self.phase == "calibrate":
                if m is not None and CALIBRATE[0] <= now <= CALIBRATE[1]:
                    self.cal.append(m)
                if now > CALIBRATE[1] and self.cal:
                    c = np.array(self.cal)
                    self.rest = (float(c[:, 0].mean()), float(np.exp(np.log(c[:, 1]).mean())))
                    self.L = self._levels()
                    self.zero = self.L.copy()
                    self._advance_stroke(now)
                elif now > CALIBRATE[1] + 5.0:
                    self.problem = "the lines couldn't be measured: is the aux cable in the blue LINE IN?"
                    self.phase, self.finished = "finished", True
            elif not self.finished:
                self.L = self._levels()
                self.v = self.U * (self.L - self.zero)
                self.p = self.p + self.v * dt
                self._update_online_model(now)
                self.records.append((
                    now, float(self.p[0]), float(self.p[1]),
                    float(self.v[0]), float(self.v[1]),
                    self.phase == "draw", self.stroke_idx,
                    float(self.duty), float(self.rate),
                ))
                self._steer(now)
            self.pending = [x for x in self.pending if now - x[0] < self.seen[x[1]][1]]
            self._publish(now)

        if self.phase in ("calibrate", "finished") or self.finished or now - self.last_cmd < DECIDE_EVERY:
            return []

        Lp = self._predicted(now)
        err = self.target - Lp
        options = []
        for axis in (0, 1):
            way = 1 if err[axis] > 0 else -1
            t_last, way_last = self.axis_last[axis]
            if way != way_last and now - t_last < self.seen[axis][1]:
                continue
            delta = way * self.step_model.predict(axis, way, Lp[axis])
            better = abs(err[axis]) - abs(err[axis] - delta)
            if better > 0.18 and abs(Lp[axis] + delta) <= self.LIMIT + 0.3:
                options.append((better + (0.05 if axis != self.last_axis else 0.0), axis, way, delta))
        if not options:
            return []

        _, axis, way, delta = max(options)
        # Mark any in-flight observations on this axis as overlapped so adaptation stays clean
        for i in range(len(self.obs_queue)):
            if self.obs_queue[i][1] == axis:
                t_c, ax, wy, lb, _ = self.obs_queue[i]
                self.obs_queue[i] = (t_c, ax, wy, lb, True)
        had_recent = any(ax == axis for _, ax, _ in self.pending)
        self.obs_queue.append((now, axis, way, float(self.L[axis]), had_recent))

        self.pending.append((now, axis, delta))
        self.axis_last[axis] = (now, way)
        self.last_axis, self.last_cmd = axis, now
        cmd = f"{axis}{1 if way > 0 else 0}"
        self.sent.append((round(now, 3), cmd))
        return [cmd]

    def _publish(self, now: float):
        with self.state["lock"]:
            st = self.state
            st["t"] = round(now, 2)
            sname = self.stroke.name if self.stroke else ""
            st["phase"] = f"{self.phase} ({sname})" if sname else self.phase
            st["cursor"] = [round(float(self.p[0]), 1), round(float(self.p[1]), 1)]
            st["steps"] = [round(float(self.L[0]), 1), round(float(self.L[1]), 1)]
            st["duty"] = None if self.duty is None else round(self.duty * 100, 2)
            st["rate"] = None if self.rate is None else round(self.rate, 2)
            st["rest"] = None if self.rest is None else [round(self.rest[0] * 100, 2), round(self.rest[1], 2)]
            st["last"] = self.sent[-1][1] if self.sent else None
            if self.records and self.records[-1][0] == now:
                _, x, y, _, _, d, _, _, _ = self.records[-1]
                st["points"].append([round(x, 1), round(y, 1), d])
            st["finished"] = self.finished
            st["problem"] = self.problem


# ---------------------------------------------------------------- runner (sim or real ULX3S board)

def run_strokes(stroke_specs: list[StrokeSpec], sim: bool = True, port: str = "auto",
                line_in: str = "line", latency: float = 0.10, U: float = DEFAULT_U,
                step_model: AdaptiveStepModel | None = None, open_browser: bool = False,
                time_limit: float = 360.0, seed: int = 0, run_path: str = "runs/w1_final.npz",
                start_pos: np.ndarray | None = None) -> dict:
    """Execute StrokeSpecs through the W1 circuit (simulated or real ULX3S board + LINE IN)."""
    f = np.load(ROOT / run_path)
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}

    tau, invert = (0.051, 0.073), (False, False)
    cal = ROOT / "logs" / "listen.json"
    if cal.exists() and not sim:
        j = json.loads(cal.read_text())
        tau = tuple(t / 1000.0 for t in j.get("line_in_time_constant_ms", [51.0, 73.0]))
        invert = tuple(j.get("input_inverts", [False, False]))

    tracker = LineTracker(tau=tau, invert=invert)
    state = dict(lock=threading.Lock(), points=[], targets=[], scores=[], phase="starting", t=0.0)
    trace = []

    if sim:
        from hil.board_sim import SimBoard, SimLink
        link = SimLink(SimBoard(load="resistor"))
        where, feed, rec, device = "simulated W1 circuit", SimFeed(trace, seed=seed), None, "simulated line-in"
    else:
        from hil import protocol as P
        from hil.link import SerialLink
        from hil.listen import LineIn
        rec = LineIn(line_in, latency="low", keep_all=False)
        link = SerialLink(port)
        where, feed, device = link.port, LineInFeed(rec), rec.name
        if not any(_answers(link, P) for _ in range(3)):
            link.close()
            raise RuntimeError(f"ULX3S on {where} is not answering. Run `run.bat prog` first.")

    server = None
    if open_browser:
        import webbrowser
        server = serve(state)
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"Live drawing canvas: {url}")
        webbrowser.open(url)
        time.sleep(1.0)

    c_strokes = [s.to_circuit_stroke() for s in stroke_specs]
    hand = AdaptiveStrokeHand(
        feed, tracker, c_strokes, state,
        step_model=step_model,
        latency=0.0 if sim else latency,
        U=U,
        start_pos=start_pos,
    )

    if rec is not None:
        rec.start()
        time.sleep(0.3)

    try:
        run_info = play(
            link, p, seconds=time_limit, auto=hand, keys=None,
            trace=trace if sim else None,
            realtime=not sim,
            out=lambda *a, **k: None,
            memories=MEMORIES,
        )
    finally:
        link.close()
        if rec is not None:
            rec.stop()
        with state["lock"]:
            state["finished"] = True
            state["phase"] = "finished"
        if server is not None:
            time.sleep(1.0)
            server.shutdown()

    # Extract pen-down polylines in art (u, v) coordinates along with real speeds
    drawn_strokes = []
    for k, cs in enumerate(c_strokes):
        rows = [r for r in hand.records if r[6] == k and r[5]]
        if rows:
            xy = np.array([[r[1], r[2]] for r in rows], dtype=float)
            uv = circuit_to_art(xy)
            speeds = np.array([math.hypot(r[3], r[4]) for r in rows], dtype=float)
            drawn_strokes.append(dict(
                name=cs.name,
                category=cs.category,
                weight=cs.weight,
                opacity=cs.opacity,
                points_uv=uv.tolist(),
                speeds=speeds.tolist(),
            ))

    return dict(
        board=where,
        device=device,
        sim=sim,
        finished=hand.finished,
        problem=hand.problem,
        frames_per_s=run_info.get("frames_per_s"),
        worst_lag_ms=run_info.get("worst_lag_ms"),
        resting_duty_pct=round(hand.rest[0] * 100, 2) if hand.rest else None,
        resting_rate_hz=round(hand.rest[1], 2) if hand.rest else None,
        total_commands=len(hand.sent),
        adaptive_updates=hand.step_model.updates,
        adaptive_weights=hand.step_model.to_dict(),
        stroke_results=hand.results,
        drawn_strokes=drawn_strokes,
        end_pos=hand.p.tolist(),
        records_count=len(hand.records),
    )


# ---------------------------------------------------------------- expressive calligraphic ink renderer

def render_ink_artwork(drawn_strokes: list[dict], out_path: Path, title: str = "",
                       subtitle: str = "", size: int = 1200, grid: bool = False,
                       planned_specs: list[StrokeSpec] | None = None,
                       show_planned: bool = False):
    """Render real circuit-drawn strokes as warm sumi-e / calligraphy ink artwork.

    Stroke width modulates directly from the real physical cursor velocity measured on the circuit
    lines (slower deliberate curves -> richer ink; sweeping fast arcs -> delicate tapered flicks).
    """
    from PIL import Image, ImageDraw, ImageFont

    SS = 2  # 2x supersampling for silky antialiased ink edges
    W = H = size * SS
    pad = int(0.06 * W)
    draw_w = W - 2 * pad

    # Warm handmade rice-paper background with subtle organic grain
    rng = np.random.default_rng(42)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 247.0
    base[:, :, 1] = 242.0
    base[:, :, 2] = 232.0
    # Subtle soft radial vignette & paper fiber texture
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W * 0.65)) ** 2 + ((yy - H / 2) / (H * 0.65)) ** 2
    vig = np.clip(1.0 - 0.055 * r2, 0.90, 1.0)[:, :, None]
    grain = rng.normal(0.0, 2.2, (H // 2, W // 2, 1)).astype(np.float32)
    grain = np.repeat(np.repeat(grain, 2, axis=0), 2, axis=1)
    paper = np.clip(base * vig + grain, 0, 255).astype(np.uint8)
    img = Image.fromarray(paper, mode="RGB").convert("RGBA")

    def uv_to_px(u, v):
        return (pad + (u / 100.0) * draw_w, pad + (v / 100.0) * draw_w)

    # Optional subtle coordinate grid for LFM3 Vision Encoder spatial grounding
    if grid:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(ov)
        for g in range(0, 101, 10):
            x0, y0 = uv_to_px(g, 0)
            x1, y1 = uv_to_px(g, 100)
            col = (160, 145, 130, 95 if g % 20 == 0 else 45)
            gd.line([(x0, y0), (x1, y1)], fill=col, width=2 if g % 20 == 0 else 1)
            x0, y0 = uv_to_px(0, g)
            x1, y1 = uv_to_px(100, g)
            gd.line([(x0, y0), (x1, y1)], fill=col, width=2 if g % 20 == 0 else 1)
            if g % 20 == 0:
                gd.text((uv_to_px(g, 0)[0] + 4, 8), str(g), fill=(120, 100, 85, 200))
                gd.text((8, uv_to_px(0, g)[1] + 4), str(g), fill=(120, 100, 85, 200))
        img = Image.alpha_composite(img, ov)

    # Optional faint planned guide strokes (diagnostic mode)
    if show_planned and planned_specs:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(ov)
        for sp in planned_specs:
            cs = sp.to_circuit_stroke()
            uv = circuit_to_art(cs.points)
            pts = [uv_to_px(u, v) for u, v in uv]
            if len(pts) > 1:
                pd.line(pts, fill=(195, 120, 90, 95), width=3)
        img = Image.alpha_composite(img, ov)

    # Draw real circuit strokes with velocity-responsive calligraphic brush width
    ink_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(ink_layer)

    for st in drawn_strokes:
        pts_uv = np.asarray(st["points_uv"], dtype=float)
        if len(pts_uv) < 2:
            continue
        speeds = np.asarray(st.get("speeds", np.full(len(pts_uv), 45.0)), dtype=float)
        weight = float(st.get("weight", 1.0))
        opacity = float(st.get("opacity", 0.92))

        # Smooth 40ms sample dots with subtle local Catmull-Rom subdivision (preserves real path!)
        px = np.array([uv_to_px(u, v) for u, v in pts_uv], dtype=float)
        n = len(px)
        # Compute normalized arc progress for natural brush entry/exit taper
        seg_d = np.hypot(np.diff(px[:, 0]), np.diff(px[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        tot = max(float(cum[-1]), 1.0)

        # Warm charcoal sumi-e ink tone
        ink_r, ink_g, ink_b = 24, 21, 19
        base_r = (0.0044 * W) * weight

        # Smooth 40ms sample positions gently with a 3-point moving filter ONLY on interior points
        # (reduces 40ms measurement jitter without altering the real circuit path)
        sm = px.copy()
        if n >= 5:
            sm[1:-1] = 0.22 * px[:-2] + 0.56 * px[1:-1] + 0.22 * px[2:]

        for i in range(n - 1):
            p1, p2 = sm[i], sm[i + 1]
            seg_dist = float(np.hypot(*(p2 - p1)))
            if seg_dist < 0.15:
                continue
            p0 = sm[max(0, i - 1)]
            p3 = sm[min(n - 1, i + 2)]
            # Dynamic dense micro-stamps so brushstroke is always silky continuous (zero beading!)
            n_sub = max(8, int(math.ceil(seg_dist / max(1.2, base_r * 0.28))))
            sub = _catmull_rom_segment(p0, p1, p2, p3, n_sub=n_sub)
            sub = np.vstack([sub, p2[None, :]])
            s0, s1 = speeds[i], speeds[i + 1]
            t_start = cum[i] / tot
            t_end = cum[i + 1] / tot
            for m in range(len(sub)):
                frac = m / max(1, len(sub) - 1)
                prog = t_start + (t_end - t_start) * frac
                spd = s0 + (s1 - s0) * frac
                # Slower physical line speed -> fuller brush; faster sweep -> graceful calligraphic taper
                vel_factor = float(np.clip(1.36 - 0.56 * (spd / 68.0), 0.52, 1.36))
                # Graceful entry/exit calligraphic brush taper
                end_taper = min(1.0, prog / 0.08) * min(1.0, (1.0 - prog) / 0.11)
                end_taper = 0.20 + 0.80 * math.sqrt(max(0.0, end_taper))
                rad = max(1.4, base_r * vel_factor * end_taper)
                alpha = int(np.clip(255 * opacity * (0.80 + 0.20 * (1.0 - min(1.0, spd / 85.0))), 55, 245))
                cx, cy = float(sub[m, 0]), float(sub[m, 1])
                idraw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(ink_r, ink_g, ink_b, alpha))

    img = Image.alpha_composite(img, ink_layer)

    # Subtle red artist chop seal in bottom-right corner (traditional sumi-e touch, crisp font)
    if not grid and title:
        seal = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(seal)
        s_sz = int(0.046 * W)
        sx0, sy0 = W - pad - s_sz - 12, H - pad - s_sz - 12
        sd.rounded_rectangle([sx0, sy0, sx0 + s_sz, sy0 + s_sz], radius=10,
                             fill=(172, 42, 34, 222), outline=(130, 28, 22, 240), width=4)
        try:
            f_seal = ImageFont.truetype("georgia.ttf", int(s_sz * 0.30))
        except Exception:
            f_seal = ImageFont.load_default()
        sd.text((sx0 + s_sz * 0.23, sy0 + s_sz * 0.12), "W1", fill=(247, 242, 232, 242), font=f_seal)
        sd.text((sx0 + s_sz * 0.14, sy0 + s_sz * 0.50), "LFM", fill=(247, 242, 232, 242), font=f_seal)
        img = Image.alpha_composite(img, seal)

    # Downsample 2x with Lanczos for crisp, gallery-grade anti-aliasing
    final = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)

    # Clean subtle caption footer
    if title or subtitle:
        d = ImageDraw.Draw(final)
        try:
            f_title = ImageFont.truetype("georgia.ttf", 22)
            f_sub = ImageFont.truetype("segoeui.ttf", 13)
        except Exception:
            f_title = f_sub = ImageFont.load_default()
        if title:
            d.text((int(0.06 * size), size - 54), title, fill=(55, 48, 42), font=f_title)
        if subtitle:
            d.text((int(0.06 * size), size - 26), subtitle, fill=(115, 105, 95), font=f_sub)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path)
    return out_path
