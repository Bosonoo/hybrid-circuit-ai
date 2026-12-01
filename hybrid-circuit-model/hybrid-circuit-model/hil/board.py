"""The board as a service: one owner of the serial port and the line-in, for the board tools (hil/board_server.py).

While it is in use, W1 runs on the real lines in real time, exactly as in `run play` (1 ms exact steps, a frame
every millisecond), and the PC's LINE IN measures the lines as in `run draw`. On top of that loop:
  - draw(shape, size): the pen holder of hil/draw.py steers the cursor around a circle or a square;
  - move(line, direction, steps): the circuit's usual commands (00/01 line 1 down/up, 10/11 line 2 down/up),
    kept within two steps either way of the drawing's resting memories, the range the circuit was trained on;
  - read(): line 1's duty and line 2's rate, measured on the real lines, and how far each is from rest;
  - off(): lines to 0 V and the loop stopped.
The loop starts on the first call and stops by itself after IDLE_OFF seconds without a call (lines to 0 V);
the board's own watchdog also drops the lines 50 ms after frames stop. Nothing here prints to stdout.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import webbrowser
from collections import deque
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hil import protocol as P  # noqa: E402
from hil.draw import (CALIBRATE, DUTY_STEP, MEMORIES, RATE_STEP, Circle, LineTracker, PenHolder,  # noqa: E402
                      SimFeed, Square, _answers, figure, save_sessions, serve)
from hil.loads import CAP_VOLTS, V_UNIT  # noqa: E402
from hil.play import CFG, DT, MIN_GAP, stream_value  # noqa: E402
from model.circuit import Circuit  # noqa: E402
from model.update import exact_step  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, PULSE  # noqa: E402
from tasks.waves import initial_states  # noqa: E402

IDLE_OFF = 120.0          # seconds without a call before the lines go off
MAX_NET = 2               # commands either way from rest, per line (the drawing's range)
SIZES = {"small": (150.0, 225.0), "medium": (200.0, 300.0), "large": (250.0, 375.0)}   # circle radius, square side (px)
DRAW_TIMEOUT = 150.0


class _NoFeed:
    """The pen holder's feed when the board loop feeds the shared tracker itself."""

    def update(self, tracker):
        pass


class SizedPenHolder(PenHolder):
    """hil.draw's pen holder with a chosen shape size, and a page that keeps polling between drawings."""

    def __init__(self, *args, size="medium", **kwargs):
        super().__init__(*args, **kwargs)
        self.R, self.S = SIZES[size]

    def _start_next(self, now):
        if not self.todo:
            self.phase, self.finished = "finished", True
            return
        kind = self.todo.pop(0)
        self.shape = Circle(self.p.copy(), R=self.R) if kind == "circle" else \
            Square(self.p.copy(), S=self.S, stop_time=0.42 + self.latency)
        self.phase, self.since = "draw", now
        self.shape_index = len(self.results)
        self.cmds_at_start = len(self.sent)
        with self.state["lock"]:
            self.state["targets"].append(dict(name=self.shape.name, path=self.shape.outline().round(1).tolist()))

    def _publish(self, now):
        super()._publish(now)
        with self.state["lock"]:
            self.state["finished"] = False          # the page keeps polling for the next drawing


class Board:
    def __init__(self, sim=False, run="runs/w1_final.npz", port="auto", line_in="line", latency=0.10,
                 open_page=True, seed=0):
        f = np.load(ROOT / run)
        self.p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}
        self.sim, self.port, self.line_in_hint = sim, port, line_in
        self.latency = 0.0 if sim else latency
        self.open_page, self.seed = open_page, seed
        self.lock = threading.RLock()
        self.thread = None
        self.stop_flag = threading.Event()
        self.ready = threading.Event()
        self.start_error = None
        self.queue = deque()
        self.net = [0, 0]
        self.tracker = None
        self.reset_to = None
        self.pen = None
        self.pen_t0 = 0.0
        self.drawing = False
        self.last_use = time.monotonic()
        self.duty = self.rate = None
        self.rest = None
        self.memories = list(MEMORIES)
        self.where = self.device = None
        self.problem = None
        self.loop_stats = {}
        self.state = dict(lock=threading.Lock(), points=[], targets=[], scores=[], phase="idle", t=0.0,
                          drawing=0, finished=False, problem=None)
        self.server = None
        self.page_url = None

    # ---------------------------------------------------------------- calls (any thread)

    def status(self):
        with self.lock:
            return dict(running=self.running, board=self.where or ("simulated board" if self.sim else "not connected"),
                        measuring_through=self.device, drawing=self.drawing, problem=self.problem,
                        page=self.page_url)

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def draw(self, shape="circle", size="medium"):
        if shape not in ("circle", "square"):
            raise ValueError("shape must be circle or square")
        if size not in SIZES:
            raise ValueError("size must be small, medium or large")
        self._ensure_running()
        with self.lock:
            if self.drawing:
                raise RuntimeError("the board is already drawing")
            self.drawing = True
        try:
            self._start_page()
            with self.state["lock"]:
                self.state["points"].clear()
                self.state["targets"].clear()
                self.state["scores"].clear()
                self.state["drawing"] += 1
                self.state["finished"] = False
            tracker = self.tracker
            pen = SizedPenHolder(_NoFeed(), tracker, [shape], self.state, latency=self.latency, size=size)
            with self.lock:
                self.queue.clear()
                self.reset_to = list(MEMORIES)      # back to the resting memories, as `run draw` starts
                self.pen_t0 = None                  # set by the loop when it attaches the pen
                self.pen = pen
            t0 = time.monotonic()
            while not pen.finished:
                if not self.running:
                    raise RuntimeError(self.problem or "the board loop stopped")
                if time.monotonic() - t0 > DRAW_TIMEOUT:
                    break
                time.sleep(0.05)
                self.last_use = time.monotonic()
            with self.lock:
                self.pen = None
                self.net = [0, 0]
                if pen.rest is not None:
                    self.rest = pen.rest
            source = "simulation" if self.sim else f"real lines through {self.device}"
            sessions = save_sessions(pen, source) if pen.results else []
            picture = None
            try:
                (ROOT / "logs").mkdir(exist_ok=True)
                figure(pen, ROOT / "logs" / "board_draw.png")
                picture = "logs/board_draw.png"
            except Exception:  # noqa: BLE001 - matplotlib may be missing in this environment
                pass
            res = pen.results[0] if pen.results else dict(shape=shape, passed=False)
            out = dict(shape=shape, size=size, drawn=bool(pen.results), passed=bool(res.get("passed")),
                       seconds=res.get("seconds"), commands=res.get("commands"),
                       board=self.where, measured_through=self.device,
                       resting_duty_pct=round(pen.rest[0] * 100, 2) if pen.rest else None,
                       resting_rate_hz=round(pen.rest[1], 2) if pen.rest else None,
                       session=sessions[0] if sessions else None, picture=picture, page=self.page_url)
            for k in ("closure_gap_pct", "radius_spread_pct", "corner_angles", "side_ratio", "corners_found", "error"):
                if k in res:
                    out[k] = round(res[k], 2) if isinstance(res[k], float) else res[k]
            if pen.problem:
                out["problem"] = pen.problem
            elif not pen.finished:
                out["problem"] = f"stopped after {DRAW_TIMEOUT:.0f} s before the shape was finished"
            self._log(dict(event="draw", **out))
            return out
        finally:
            with self.lock:
                self.drawing = False
                self.pen = None
            self.last_use = time.monotonic()

    def move(self, line, direction, steps=1):
        line, steps = int(line), int(steps)
        if line not in (1, 2):
            raise ValueError("line must be 1 or 2")
        if direction not in ("up", "down"):
            raise ValueError("direction must be up or down")
        steps = max(1, min(steps, 2 * MAX_NET))
        self._ensure_running()
        before = self.read(wait=True)             # also waits for the resting values after a fresh start
        with self.lock:
            if self.drawing:
                raise RuntimeError("the board is drawing; try again when it has finished")
            way = 1 if direction == "up" else -1
            room = MAX_NET - way * self.net[line - 1]
            n = max(0, min(steps, room))
            for _ in range(n):
                self.queue.append(f"{line - 1}{1 if way > 0 else 0}")
            self.net[line - 1] += way * n
            net = list(self.net)
        t0 = time.monotonic()
        while self.queue and time.monotonic() - t0 < 10:
            time.sleep(0.05)
        time.sleep(0.9 if n else 0.0)               # let the change show on the line and in the measurement
        after = self.read(wait=False)
        self.last_use = time.monotonic()
        out = dict(line=line, direction=direction, steps_asked=steps, steps_done=n,
                   steps_from_rest=net[line - 1], limit=MAX_NET,
                   before={k: before.get(k) for k in ("line1_duty_pct", "line2_rate_hz")},
                   after={k: after.get(k) for k in ("line1_duty_pct", "line2_rate_hz")})
        if n < steps:
            out["note"] = f"line {line} can go at most {MAX_NET} steps {direction} from rest; it is now at {net[line - 1]:+d}"
        self._log(dict(event="move", **out))
        return out

    def read(self, wait=True):
        self._ensure_running()
        if wait:
            t0 = time.monotonic()
            while (self.duty is None or self.rest is None) and time.monotonic() - t0 < 4.0 and self.running:
                time.sleep(0.05)
        self.last_use = time.monotonic()
        with self.lock:
            out = dict(line1_duty_pct=None if self.duty is None else round(self.duty * 100, 2),
                       line2_rate_hz=None if self.rate is None else round(self.rate, 2),
                       measured_through=self.device or ("simulated line-in" if self.sim else None),
                       commands_from_rest=dict(line1=self.net[0], line2=self.net[1]),
                       memory_nodes=dict(M1=round(self.memories[0], 3), M2=round(self.memories[1], 3)),
                       drawing=self.drawing)
            if self.rest is not None:
                out["rest"] = dict(line1_duty_pct=round(self.rest[0] * 100, 2), line2_rate_hz=round(self.rest[1], 2))
                if self.duty is not None and self.rate is not None:
                    out["steps_from_rest"] = dict(line1=round((self.duty - self.rest[0]) / DUTY_STEP, 1),
                                                  line2=round(float(np.log(self.rate / self.rest[1])) / RATE_STEP, 1))
            if self.duty is None:
                out["note"] = "no measurement yet: is the aux cable in the blue LINE IN?"
        return out

    def off(self):
        was = self.running
        self.stop()
        return dict(lines="off (0 V)", was_running=was)

    def stop(self):
        self.stop_flag.set()
        t = self.thread
        if t is not None:
            t.join(timeout=5)
        self.thread = None

    def close(self):
        self.stop()
        if self.server is not None:
            self.server.shutdown()
            self.server = None

    # ---------------------------------------------------------------- the loop

    def _ensure_running(self):
        with self.lock:
            self.last_use = time.monotonic()
            if self.running:
                return
            self.stop_flag.clear()
            self.ready.clear()
            self.start_error = None
            self.problem = None
            self.queue.clear()
            self.net = [0, 0]
            self.rest = None
            self.duty = self.rate = None
            self.reset_to = None
            self.thread = threading.Thread(target=self._run, name="board-loop", daemon=True)
            self.thread.start()
        if not self.ready.wait(timeout=20):
            raise RuntimeError("the board loop did not start in 20 s")
        if self.start_error:
            raise RuntimeError(self.start_error)

    def _open(self):
        """(link, feed, recorder, trace)"""
        tau, invert = (0.051, 0.073), (False, False)
        cal = ROOT / "logs" / "listen.json"
        if cal.exists() and not self.sim:
            j = json.loads(cal.read_text())
            tau = tuple(t / 1000.0 for t in j.get("line_in_time_constant_ms", [51.0, 73.0]))
            invert = tuple(j.get("input_inverts", [False, False]))
        self.tracker = LineTracker(tau=tau, invert=invert)
        if self.sim:
            from hil.board_sim import SimBoard, SimLink
            trace = []
            self.where, self.device = "simulated board", "simulated line-in"
            return SimLink(SimBoard(load="resistor")), SimFeed(trace, seed=self.seed), None, trace
        from hil.link import SerialLink
        from hil.listen import LineIn
        link = SerialLink(self.port)
        if not any(_answers(link, P) for _ in range(3)):
            link.close()
            raise RuntimeError(f"the board on {link.port} isn't answering: it loses its design when unplugged. "
                               "Run `run prog` in the circuit project, then try again.")
        try:
            rec = LineIn(self.line_in_hint, latency="low", keep_all=False)
        except BaseException as e:  # LineIn raises SystemExit when the input is missing
            link.close()
            raise RuntimeError(str(e)) from None
        self.where, self.device = link.port, rec.name
        from hil.draw import LineInFeed
        return link, LineInFeed(rec), rec, None

    def _run(self):
        link = rec = None
        frames = 0
        try:
            link, feed, rec, trace = self._open()
            topo = build_wave_topology()
            circ = Circuit(topo)
            r = topo.roles
            outs, mem = [r["OUT1"], r["OUT2"]], [r["M1"], r["M2"]]
            v = initial_states(circ, 1, np.random.default_rng(self.seed))
            v[0, mem[0]], v[0, mem[1]] = MEMORIES
            quiet = np.zeros((1, 2))
            for _ in range(int(round(CFG.warm / DT))):      # let the waves settle before the lines come on
                v = exact_step(circ, self.p, v, quiet, DT)
            link.send(P.config_frame(cap=12))
            if rec is not None:
                rec.start()
        except Exception as e:  # noqa: BLE001
            self.start_error = str(e)
            if link is not None:
                link.close()
            self.ready.set()
            return
        self.ready.set()
        active, last_onset, s = [], -1e9, 0
        worst_lag, skipped, last_rx, last_measure, cal = 0.0, 0, 0.0, 0.0, []
        t0 = time.perf_counter()
        try:
            while not self.stop_flag.is_set():
                now = time.perf_counter() - t0
                with self.lock:
                    if self.reset_to is not None:            # a drawing starts from the resting memories
                        v[0, mem[0]], v[0, mem[1]] = self.reset_to
                        self.reset_to = None
                        active = []
                    if self.pen is not None and self.pen_t0 is None:
                        self.pen_t0 = now
                    pen, pen_t0 = self.pen, self.pen_t0
                    if pen is None and not self.drawing and time.monotonic() - self.last_use > IDLE_OFF:
                        break

                if now - last_measure >= 0.04:                 # measure the lines (the pen holder reads the same tracker)
                    last_measure = now
                    feed.update(self.tracker)
                    if trace is not None:
                        del trace[:]
                        feed.i = 0
                    m = self.tracker.measure()
                    if m is not None:
                        self.duty, self.rate = m
                        if self.rest is None and pen is None and self.net == [0, 0]:
                            if CALIBRATE[0] <= now <= CALIBRATE[1]:
                                cal.append(m)
                            elif now > CALIBRATE[1] and cal:
                                c = np.array(cal)
                                self.rest = (float(c[:, 0].mean()), float(np.exp(np.log(c[:, 1]).mean())))
                if pen is not None and not pen.finished:
                    for c in pen.poll(now - pen_t0):
                        self.queue.append(c)

                target = int(now / DT) + 1
                worst_lag = max(worst_lag, (target - 1 - s) * DT)
                if target - s > 100:                           # more than 0.1 s behind: skip ahead
                    skipped += target - 1 - s
                    s = target - 1
                while s < target:
                    t = s * DT
                    if self.queue and t >= last_onset + MIN_GAP:
                        c = self.queue.popleft()
                        line, way = COMMANDS[c]
                        active.append((t, line, way))
                        last_onset = t
                    active = [e for e in active if t - e[0] < PULSE]
                    v = exact_step(circ, self.p, v, stream_value(t + 0.5 * DT, active), DT)
                    s += 1
                    if trace is not None:
                        trace.append((float(np.clip(v[0, outs[0]] * V_UNIT, 0, CAP_VOLTS)),
                                      float(np.clip(v[0, outs[1]] * V_UNIT, 0, CAP_VOLTS))))
                self.memories = [float(v[0, mem[0]]), float(v[0, mem[1]])]

                v_cmd = np.clip(v[0, outs] * V_UNIT, 0.0, CAP_VOLTS)
                link.send(P.step_frame(frames, v_cmd[0], v_cmd[1]))
                frames += 1
                if frames % 50 == 0:
                    if link.drain():
                        last_rx = now
                    elif now - last_rx > 2.0:
                        self.problem = "the board stopped answering (unplugged, or its design was lost: run prog)"
                        break

                next_t = s * DT                                # wait for the next millisecond
                wait = next_t - (time.perf_counter() - t0)
                if wait > 0.002:
                    time.sleep(wait - 0.0015)
                while time.perf_counter() - t0 < next_t:
                    pass
        except Exception:  # noqa: BLE001
            self.problem = "board loop error: " + traceback.format_exc(limit=3)
        finally:
            try:
                link.send(P.step_frame(frames, 0.0, 0.0))      # lines off (the watchdog would do it in 50 ms anyway)
                link.drain()
            finally:
                link.close()
                if rec is not None:
                    rec.stop()
            elapsed = time.perf_counter() - t0
            self.loop_stats = dict(seconds=round(elapsed, 1), frames=frames,
                                   frames_per_s=round(frames / max(elapsed, 1e-9)),
                                   worst_lag_ms=round(worst_lag * 1000, 1), skipped_steps=skipped)
            self._log(dict(event="loop stopped", problem=self.problem, **self.loop_stats))

    # ---------------------------------------------------------------- page and log

    def _start_page(self):
        if self.server is None:
            self.server = serve(self.state)
            self.page_url = f"http://127.0.0.1:{self.server.server_address[1]}/"
            if self.open_page:
                webbrowser.open(self.page_url)

    def _log(self, row):
        try:
            (ROOT / "logs").mkdir(exist_ok=True)
            with open(ROOT / "logs" / "board_server.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), sim=self.sim, **row)) + "\n")
        except OSError:
            pass
