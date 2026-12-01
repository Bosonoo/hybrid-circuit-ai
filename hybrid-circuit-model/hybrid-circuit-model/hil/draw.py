"""Drawing test (goal 2) on the real board: the wave circuit steers a cursor around a circle, then a square.

    python -m hil.draw                  # the board, with an aux cable into the PC's blue LINE IN (about 1.5 min)
    python -m hil.draw --sim            # no hardware: simulated board and line-in
    python -m hil.draw --shapes circle  # just one shape

The loop, all through the real lines:
  1. the circuit plays on the board's jack in real time (as in run play);
  2. the PC's LINE IN measures the two real lines (as in run listen): line 1's
     duty (pulse width over period) and line 2's rate;
  3. those set the cursor's speed: line 1's duty above its resting value moves it
     right, below moves it left; line 2's rate above rest moves it up, below down;
  4. a controller (the pen holder) looks at where the cursor is and sends the
     circuit its usual commands, at most one every 0.35 s (01 line 1 up = faster
     right, 00 down, 11 line 2 up = faster up, 10 down), never more than two
     steps either way from rest, to steer the cursor around the shape.
The cursor lives in the drawing page this opens in the browser (the PC's own
mouse pointer is never moved). The Pico mouse can take the line-in's place later.

Results: logs/draw.txt, logs/draw.json, logs/draw.png, and each shape as a
session in app/sessions, scored with app/shapes.py (circle: closure gap within
5% and radius spread within 10% of the radius; square: four corners within 10
degrees of square, sides within 10% of each other).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from hil.listen import crossings, features  # noqa: E402
from hil.play import play  # noqa: E402
from shapes import pen_down_path, resample, score_circle, score_square  # noqa: E402

U = 30.0                # cursor speed for one command step away from rest, pixels per second
MAX_STEPS = 2           # commands either way from rest, per line
DUTY_STEP = 0.034       # line 1 duty change per command, roughly (measured by run listen)
RATE_STEP = 0.113       # line 2 log-rate change per command, roughly (12% per command)
DECIDE_EVERY = 0.35     # seconds between the pen holder's commands
MEASURE_EVERY = 0.04    # seconds between measurements of the lines
CALIBRATE = (1.2, 2.8)  # seconds: the resting duty and rate are averaged over this stretch
MEMORIES = (0.60, 0.50) # starting memory levels: room for two steps either way on both lines
PORT = 8765

# How far one command really moves a line's level, by where the level starts: the
# memory's write isn't symmetric (down steps are bigger than up steps near rest)
# and level isn't linear in memory. Measured on the circuit itself, whose real
# lines match it within 0.2 duty points (run listen). Levels are in steps from rest.
STEP_TABLE = {
    (0, +1): ([-4.10, -3.42, -2.51, 0.00, 0.70, 1.45], [0.69, 0.91, 1.02, 0.70, 0.75, 0.59]),
    (0, -1): ([-3.31, -2.26, -1.06, 0.16, 1.24, 2.04], [0.79, 1.05, 1.21, 1.21, 1.08, 0.80]),
    (1, +1): ([-4.67, -3.85, -2.77, 0.00, 0.92, 1.95], [0.82, 1.08, 1.18, 0.92, 1.03, 0.89]),
    (1, -1): ([-3.61, -2.35, -0.95, 0.49, 1.82, 2.84], [1.06, 1.26, 1.40, 1.43, 1.33, 1.02]),
}


def step_size(axis, way, level):
    xs, ys = STEP_TABLE[(axis, way)]
    return float(np.interp(level, xs, ys))


# ---------------------------------------------------------------- measuring the lines

class LineTracker:
    """Each line's duty and rate, live, from 1 kHz samples of what the line-in recorded.

    The line-in's capacitor is undone as samples arrive (time constants from run
    listen), with a slow 2 s leak so the result can't wander; the midpoint
    crossings then don't depend on the steady level.
    """

    def __init__(self, tau=(0.051, 0.073), invert=(False, False), keep=1.2):
        self.a = [t / (t + 0.001) for t in tau]
        self.sign = [-1.0 if i else 1.0 for i in invert]
        self.leak = 1.0 - 1.0 / 2000.0
        self.prev_y = [0.0, 0.0]
        self.x = [0.0, 0.0]
        self.keep = int(keep * 1000)
        self.buf = np.zeros((0, 2))
        self.pending = np.zeros((0, 2))

    def feed_audio(self, blocks, fs):
        if not blocks:
            return
        per = int(round(fs / 1000))
        data = np.concatenate([self.pending] + list(blocks))
        n = len(data) // per
        self.pending = data[n * per:]
        if n:
            self.feed_1k(data[: n * per].reshape(n, per, 2).mean(axis=1))

    def feed_1k(self, y):
        out = np.empty((len(y), 2))
        for c in range(2):
            a, px, py = self.a[c], self.x[c], self.prev_y[c]
            col = np.asarray(y)[:, c] * self.sign[c]
            for k in range(len(col)):
                px = self.leak * px + col[k] / a - py
                py = col[k]
                out[k, c] = px
            self.x[c], self.prev_y[c] = px, py
        self.buf = np.vstack([self.buf, out])[-self.keep:]

    def measure(self):
        """(line 1 duty over the last 0.3 s, line 2 rate over the last 0.45 s), or None."""
        if len(self.buf) < 900:
            return None
        T = len(self.buf) * 0.001
        r1, f1 = crossings(self.buf[:, 0])
        r2, f2 = crossings(self.buf[:, 1])
        _, duty = features(r1, f1, T - 0.30, T)
        rate, _ = features(r2, f2, T - 0.45, T)
        if not (np.isfinite(duty) and np.isfinite(rate)) or rate <= 0:
            return None
        return float(duty), float(rate)


class LineInFeed:
    """The real line-in."""

    def __init__(self, rec):
        self.rec = rec

    def update(self, tracker):
        tracker.feed_audio(self.rec.take(), self.rec.fs)


class SimFeed:
    """A simulated line-in for --sim: the circuit's own line voltages through a capacitor, plus noise."""

    def __init__(self, trace, tau=(0.051, 0.073), gain=0.52, noise=3e-4, seed=0):
        self.trace, self.i = trace, 0
        self.a = [t / (t + 0.001) for t in tau]
        self.gain, self.noise = gain, noise
        self.y, self.px = [0.0, 0.0], [0.0, 0.0]
        self.rng = np.random.default_rng(seed)

    def update(self, tracker):
        new = np.asarray(self.trace[self.i:], dtype=float)
        self.i = len(self.trace)
        if len(new) == 0:
            return
        out = np.empty_like(new)
        for c in range(2):
            for k in range(len(new)):
                self.y[c] = self.a[c] * (self.y[c] + new[k, c] - self.px[c])
                self.px[c] = new[k, c]
                out[k, c] = self.gain * self.y[c]
        tracker.feed_1k(out + self.rng.normal(0, self.noise, out.shape))


# ---------------------------------------------------------------- shapes
# Each shape says, from where the cursor is and how it is moving, the velocity it
# wants (pixels per second) and whether it wants to move or to come to a stop.

class Circle:
    name = "circle"

    def __init__(self, start, R=200.0, ahead=0.2):
        self.start = np.array(start, dtype=float)
        self.best_gap = float("inf")
        self.c = np.array([start[0] - R, start[1]])
        self.R, self.ahead = R, ahead
        self.prev = 0.0
        self.swept = 0.0

    def outline(self):
        th = np.linspace(0, 2 * np.pi, 121)
        return np.stack([self.c[0] + self.R * np.cos(th), self.c[1] + self.R * np.sin(th)], 1)

    def want(self, p, v, now):
        """(velocity wanted, "move" or "stop"), or None when the shape is finished."""
        rel = p - self.c
        ang = math.atan2(rel[1], rel[0])
        self.swept += (ang - self.prev + math.pi) % (2 * math.pi) - math.pi
        self.prev = ang
        if self.swept >= 2 * math.pi - 0.4:          # closing: lift the pen where it comes nearest the start
            gap = float(np.hypot(*(p - self.start)))
            if gap > self.best_gap + 1.0 or self.swept >= 2 * math.pi + 0.4:
                return None
            self.best_gap = min(self.best_gap, gap)
        r = float(np.hypot(*rel)) or 1.0
        a = ang + self.ahead                       # aim a little ahead: the lines answer ~0.6 s late
        tangent = np.array([-math.sin(a), math.cos(a)])
        u = tangent + 3.0 * (self.R - r) / self.R * (rel / r)
        if self.swept >= 2 * math.pi - 0.6:          # last stretch: head for the starting point itself
            to_start = self.start - p
            if float(np.hypot(*to_start)) > 1.0:
                u = to_start
        return MAX_STEPS * U * u / (np.hypot(*u) or 1.0), "move"

    def stopped(self, now):
        pass


class Square:
    name = "square"

    def __init__(self, start, S=300.0, stop_time=0.42):
        k = np.asarray(start, dtype=float)
        self.K = [k + S * np.array(o) for o in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))]
        self.side, self.phase = 0, "go"
        self.cross = 0
        self.stop_time = stop_time

    def outline(self):
        return np.array(self.K)

    def want(self, p, v, now):
        if self.side == 4:
            return None
        if self.phase == "stop":
            return np.zeros(2), "stop"
        a, b = self.K[self.side], self.K[self.side + 1]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        left = float((b - p) @ d)                  # still to go along this side
        off = float((p - a) @ nrm)                 # how far off the side's line (left of travel is +)
        if left <= abs(float(v @ d)) * self.stop_time + 1.0:
            self.phase = "stop"                    # coast into the corner while the lines come back to rest
            return np.zeros(2), "stop"
        off += float(v @ nrm) * 0.6                # where it will be once the lines have answered
        if left < 80.0:
            self.cross = 0                         # no sideways corrections going into a corner
        elif abs(off) > 14.0:
            self.cross = -1 if off > 0 else 1      # steer back toward the side's line, one step
        elif abs(off) < 5.0:
            self.cross = 0
        return U * (MAX_STEPS * d + self.cross * nrm), "move"

    def stopped(self, now):
        """Called once the cursor has come to rest at a corner."""
        self.side += 1
        self.phase, self.cross = "go", 0


# ---------------------------------------------------------------- the pen holder

class PenHolder:
    """Measures the lines, moves the cursor and chooses the circuit's commands; play()'s `auto`.

    Levels: how far each line is from its resting value, in command steps
    (line 1: duty / DUTY_STEP; line 2: log rate / RATE_STEP). The cursor's
    velocity is U times (levels - zero), where zero is the levels' value the last
    time the cursor was brought to rest. Commands move the levels toward what the
    shape wants, allowing for commands sent but not yet seen in the measurements
    (they take about 0.7 s to show fully; how big each will be comes from
    STEP_TABLE). Levels stay within 2.2 steps of rest,
    inside the range the circuit was trained on. When the cursor is to stop at a
    square's corner, the lines are brought as close to the zero as whole commands allow and
    that point becomes the new zero, so the cursor stands exactly still; between
    shapes (pen up) they are brought back near rest first, like lifting a mouse.
    """

    LIMIT = 2.2
    # A command starts to show in the measured level this long after it is sent and has shown
    # fully by the second time (line 1, line 2), measured on the circuit; the real line-in adds
    # its own delay (latency). Before then, the pen holder predicts the rest of the step.
    SEEN = ((0.11, 0.45), (0.13, 0.57))

    def __init__(self, feed, tracker, shapes, state, latency=0.0):
        self.feed, self.tracker, self.state = feed, tracker, state
        self.todo = list(shapes)
        self.phase = "calibrate"
        self.p = np.zeros(2)
        self.v = np.zeros(2)
        self.L = np.zeros(2)
        self.zero = np.zeros(2)
        self.target = np.zeros(2)
        self.rest, self.cal = None, []
        self.duty = self.rate = None
        self.last_measure = 0.0
        self.last_cmd = -1.0
        self.last_axis = 1
        self.pending = []           # (time, axis, way)
        self.shape = None
        self.shape_index = 0
        self.since = 0.0
        self.finished = False
        self.problem = None
        self.records = []           # (t, x, y, down, shape index)
        self.sent = []              # (t, command)
        self.results = []
        self.rezeros = 0
        self.latency = latency
        self.seen = [(a + latency, b + latency) for a, b in self.SEEN]
        self.axis_last = [(-9.0, 0), (-9.0, 0)]     # per line: (time, way) of its last command

    def _levels(self):
        d0, r0 = self.rest
        return np.array([(self.duty - d0) / DUTY_STEP, math.log(self.rate / r0) / RATE_STEP])

    def _predicted(self, now):
        L = self.L.copy()
        for t, axis, delta in self.pending:
            a, b = self.seen[axis]
            L[axis] += delta * float(np.clip(1.0 - (now - t - a) / (b - a), 0.0, 1.0))
        return L

    def _start_next(self, now):
        if not self.todo:
            self.phase, self.finished = "finished", True
            return
        kind = self.todo.pop(0)
        self.shape = Circle(self.p.copy()) if kind == "circle" else \
            Square(self.p.copy(), stop_time=0.42 + self.latency)
        self.phase, self.since = "draw", now
        self.shape_index = len(self.results)
        self.cmds_at_start = len(self.sent)
        with self.state["lock"]:
            self.state["targets"].append(dict(name=self.shape.name, path=self.shape.outline().round(1).tolist()))

    def _rested(self, now, ref):
        """Lines as close to ref as commands get them (within 0.75 of a step), nothing on the way: new zero."""
        quiet = all(now - t > self.seen[axis][1] for t, axis, _ in self.pending)
        if quiet and np.all(np.abs(self.L - ref) < 0.75):
            self.zero = self.L.copy()
            self.v = np.zeros(2)
            self.rezeros += 1
            return True
        return False

    def poll(self, now):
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
                    self._start_next(now)
                elif now > CALIBRATE[1] + 5.0:
                    self.problem = "the lines couldn't be measured: is the aux cable in the blue LINE IN?"
                    self.phase, self.finished = "finished", True
            elif not self.finished:
                self.L = self._levels()
                self.v = U * (self.L - self.zero)
                self.p = self.p + self.v * dt
                self.records.append((now, float(self.p[0]), float(self.p[1]), self.phase == "draw", self.shape_index))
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
                continue                                         # don't reverse before the last step has shown
            delta = way * step_size(axis, way, Lp[axis])
            better = abs(err[axis]) - abs(err[axis] - delta)    # how much closer this command gets
            if better > 0.2 and abs(Lp[axis] + delta) <= self.LIMIT + 0.3:
                options.append((better + (0.05 if axis != self.last_axis else 0.0), axis, way, delta))
        if not options:
            return []
        _, axis, way, delta = max(options)
        self.pending.append((now, axis, delta))
        self.axis_last[axis] = (now, way)
        self.last_axis, self.last_cmd = axis, now
        cmd = f"{axis}{1 if way > 0 else 0}"
        self.sent.append((round(now, 3), cmd))
        return [cmd]

    def _steer(self, now):
        if self.phase == "draw":
            out = self.shape.want(self.p, self.v, now)
            if out is None:
                self._finish_shape(now)
            else:
                vel, mode = out
                if mode == "move":
                    self.target = np.clip(self.zero + vel / U, -self.LIMIT, self.LIMIT)
                else:                                   # stop where it is: back to the current zero
                    self.target = self.zero.copy()
                    if self._rested(now, self.zero):
                        self.shape.stopped(now)
        if self.phase == "settle":                      # pen up: recentre the lines on their resting values
            self.target = np.zeros(2)
            if self._rested(now, np.zeros(2)) or now - self.since > 6.0:
                self._start_next(now)

    def _finish_shape(self, now):
        k = self.shape_index
        ev = [dict(t=t, x=x, y=-y, down=d) for t, x, y, d, s in self.records if s == k and d]
        res = dict(shape=self.shape.name, seconds=round(now - self.since, 1),
                   commands=len(self.sent) - self.cmds_at_start)
        try:
            t, x, y = pen_down_path(ev)
            _, xs, ys = resample(t, x, y)
            res.update(score_circle(xs, ys) if self.shape.name == "circle" else score_square(xs, ys))
        except Exception as e:  # noqa: BLE001
            res.update(passed=False, error=str(e))
        self.results.append(res)
        self.phase, self.since = "settle", now
        self.target = np.zeros(2)
        with self.state["lock"]:
            self.state["scores"].append(res)

    def _publish(self, now):
        with self.state["lock"]:
            st = self.state
            st["t"] = round(now, 2)
            st["phase"] = {"draw": f"drawing a {self.shape.name if self.shape else ''}", "settle": "pen up, coming to rest",
                           "calibrate": "measuring the resting lines"}.get(self.phase, self.phase)
            st["cursor"] = [round(float(self.p[0]), 1), round(float(self.p[1]), 1)]
            st["steps"] = [round(float(self.L[0]), 1), round(float(self.L[1]), 1)]
            st["duty"] = None if self.duty is None else round(self.duty * 100, 2)
            st["rate"] = None if self.rate is None else round(self.rate, 2)
            st["rest"] = None if self.rest is None else [round(self.rest[0] * 100, 2), round(self.rest[1], 2)]
            st["last"] = self.sent[-1][1] if self.sent else None
            if self.records and self.records[-1][0] == now:
                _, x, y, d, _ = self.records[-1]
                st["points"].append([round(x, 1), round(y, 1), d])
            st["finished"] = self.finished
            st["problem"] = self.problem


# ---------------------------------------------------------------- the page

def serve(state):
    page = (ROOT / "app" / "live.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/live.html"):
                body, kind = page, "text/html; charset=utf-8"
            elif url.path == "/state":
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                with state["lock"]:
                    out = {k: v for k, v in state.items() if k not in ("lock", "points")}
                    out["points"] = state["points"][since:]
                    out["total"] = len(state["points"])
                body, kind = json.dumps(out).encode(), "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        allow_reuse_address = sys.platform != "win32"   # on Windows, reuse lets two programs share the port

    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:                                  # port taken: let Windows pick one
        server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------------------------------------------------------------- results

def save_sessions(pen, source):
    out = []
    stamp = time.strftime("%Y-%m-%dT%H-%M-%S")
    for k, res in enumerate(pen.results):
        path = ROOT / "app" / "sessions" / f"{stamp}_model_{res['shape']}.jsonl"
        path.parent.mkdir(exist_ok=True)
        rows = [json.dumps({"settings": dict(session=path.stem, mode="model", shape=res["shape"], source=source)})]
        prev = None
        for t, x, y, d, s in pen.records:
            if s != k:
                continue
            dx, dy = (0.0, 0.0) if prev is None else (x - prev[0], -(y - prev[1]))
            rows.append(json.dumps(dict(t=round(t, 3), x=round(x, 2), y=round(-y, 2), dx=round(dx, 2),
                                        dy=round(dy, 2), down=d)))
            prev = (x, y)
        path.write_text("\n".join(rows) + "\n")
        out.append(str(path.relative_to(ROOT)))
    return out


def figure(pen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, GRID, PATH, TARGET, MOVE = "#2b2b2b", "#e6e6e6", "#1f6feb", "#9a9a9a", "#c9d7ee"
    n = max(1, len(pen.results))
    fig, axs = plt.subplots(1, n, figsize=(5.2 * n, 5.4), constrained_layout=True, squeeze=False)
    rec = np.array([(x, y, d, s) for _, x, y, d, s in pen.records]) if pen.records else np.zeros((0, 4))
    for k, ax in enumerate(axs[0]):
        res = pen.results[k] if k < len(pen.results) else None
        tgt = np.array(pen.state["targets"][k]["path"]) if k < len(pen.state["targets"]) else None
        if tgt is not None:
            ax.plot(tgt[:, 0], tgt[:, 1], color=TARGET, lw=1.5, ls="--", label="target")
        mine = rec[rec[:, 3] == k] if len(rec) else rec
        if len(mine):
            ax.plot(mine[:, 0], mine[:, 1], color=MOVE, lw=1.2, label="pen up")
            down = mine[mine[:, 2] == 1]
            if len(down):
                ax.plot(down[:, 0], down[:, 1], color=PATH, lw=2, label="drawn by the real lines")
                ax.plot(down[0, 0], down[0, 1], "o", color=PATH, ms=6)
        if res:
            ok = "PASS" if res.get("passed") else "FAIL"
            if res["shape"] == "circle":
                detail = f"gap {res.get('closure_gap_pct', float('nan')):.1f}%, radius spread {res.get('radius_spread_pct', float('nan')):.1f}%"
            else:
                detail = (f"corners {res.get('corner_angles')}, sides {res.get('side_ratio')}"
                          if "corner_angles" in res else f"{res.get('corners_found', '?')} corners found")
            ax.set_title(f"{res['shape'].capitalize()}: {ok}\n{detail}", loc="left", color=INK, fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax.set_xlabel("pixels", color=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/w1_final.npz")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--device", default="line")
    ap.add_argument("--shapes", default="circle,square")
    ap.add_argument("--sim", action="store_true", help="simulated board and line-in")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--limit", type=float, default=240.0, help="give up after this many seconds")
    ap.add_argument("--latency", type=float, default=0.10, help="the line-in's delay, seconds (real board only)")
    ap.add_argument("--seed", type=int, default=0, help="simulated line-in noise (--sim only)")
    args = ap.parse_args()
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip() in ("circle", "square")]
    f = np.load(ROOT / args.run)
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}

    tau, invert = (0.051, 0.073), (False, False)
    cal = ROOT / "logs" / "listen.json"
    if cal.exists() and not args.sim:
        j = json.loads(cal.read_text())
        tau = tuple(t / 1000.0 for t in j.get("line_in_time_constant_ms", [51.0, 73.0]))
        invert = tuple(j.get("input_inverts", [False, False]))
    tracker = LineTracker(tau=tau, invert=invert)
    state = dict(lock=threading.Lock(), points=[], targets=[], scores=[], phase="starting", t=0.0)
    trace = []
    if args.sim:
        from hil.board_sim import SimBoard, SimLink
        link, where, feed, rec, device = SimLink(SimBoard(load="resistor")), "the simulated board", SimFeed(trace, seed=args.seed), None, "simulated line-in"
    else:
        from hil import protocol as P
        from hil.link import SerialLink
        from hil.listen import LineIn
        rec = LineIn(args.device, latency="low", keep_all=False)
        link = SerialLink(args.port)
        where, feed, device = link.port, LineInFeed(rec), rec.name
        if not any(_answers(link, P) for _ in range(3)):
            link.close()
            print(f"The board on {where} isn't answering: it loses its design when unplugged. Run prog, then try again.")
            return 2
    server = serve(state)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Drawing page: {url}")
    if not args.no_browser and not args.sim:
        webbrowser.open(url)
        time.sleep(1.5)
    pen = PenHolder(feed, tracker, shapes, state, latency=0.0 if args.sim else args.latency)
    if rec is not None:
        rec.start()
        time.sleep(0.3)
    print(f"Board on {where}; measuring through {device}. Resting for {CALIBRATE[1]:.0f} s, then drawing: {', '.join(shapes)}.")
    run = play(link, p, seconds=args.limit, auto=pen, keys=None, trace=trace if args.sim else None,
               realtime=not args.sim, out=lambda *a, **k: None, memories=MEMORIES)
    link.close()
    if rec is not None:
        rec.stop()
    with state["lock"]:
        state["finished"] = True
        state["phase"] = "finished"
    sessions = save_sessions(pen, f"real lines through {device}" if not args.sim else "simulation")
    rep = dict(run=args.run, board=str(where), device=device, frames_per_s=run["frames_per_s"],
               worst_lag_ms=run["worst_lag_ms"], resting_duty_pct=round(pen.rest[0] * 100, 2) if pen.rest else None,
               resting_rate_hz=round(pen.rest[1], 2) if pen.rest else None, shapes=pen.results,
               commands=pen.sent, sessions=sessions, finished=pen.finished)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "draw.json").write_text(json.dumps(rep, indent=2))
    lines = [f"Drawing test: {args.run} on {where}, lines measured through {device}.",
             f"Frames {run['frames_per_s']} a second, worst lag {run['worst_lag_ms']} ms. Resting line 1 duty "
             f"{rep['resting_duty_pct']}%, line 2 rate {rep['resting_rate_hz']} Hz.", ""]
    for r in pen.results:
        ok = "PASS" if r.get("passed") else "FAIL"
        if r["shape"] == "circle":
            lines.append(f"{ok}  circle in {r['seconds']} s with {r['commands']} commands: closure gap "
                         f"{r.get('closure_gap_pct', float('nan')):.1f}% (pass <= 5), radius spread "
                         f"{r.get('radius_spread_pct', float('nan')):.1f}% (pass <= 10)")
        else:
            detail = (f"corner angles {r.get('corner_angles')} (pass within 10 of 90), side ratio {r.get('side_ratio')} "
                      f"(pass <= 1.10)" if "corner_angles" in r else f"{r.get('corners_found', '?')} corners found (needs 4)")
            lines.append(f"{ok}  square in {r['seconds']} s with {r['commands']} commands: {detail}")
    if pen.problem:
        lines.append(f"PROBLEM: {pen.problem}")
    elif not pen.finished:
        lines.append(f"Stopped after {args.limit:.0f} s before finishing every shape.")
    try:
        figure(pen, ROOT / "logs" / "draw.png")
        lines += ["", "Picture: logs/draw.png"]
    except Exception as e:  # noqa: BLE001
        lines += ["", f"(no picture: {e})"]
    print("\n".join(lines))
    (ROOT / "logs" / "draw.txt").write_text("\n".join(lines) + "\n")
    time.sleep(2.0)                      # let the page fetch the final state
    server.shutdown()
    return 0


def _answers(link, P):
    try:
        P.parse_reply(link.exchange(P.step_frame(240, 0.0, 0.0)))
        return True
    except (TimeoutError, ValueError):
        link.resync()
        return False


if __name__ == "__main__":
    sys.exit(main())
