"""LFM3 Chat: a small desktop app for talking to LFM3-Omni-2B on this PC, by text or by voice.

Start it from the desktop shortcut, or:  lfm3\\.venv\\Scripts\\pythonw.exe lfm3\\app.py
Everything runs locally and offline. Nothing is saved except logs\\app.log (errors and timings, no chat text).
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
LOGS.mkdir(exist_ok=True)

# pythonw has no console: send stray output to the log so libraries that print don't crash
_log_file = open(LOGS / "app.log", "a", encoding="utf-8", buffering=1)
if sys.stdout is None:
    sys.stdout = _log_file
if sys.stderr is None:
    sys.stderr = _log_file
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def log(msg: str):
    _log_file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np

SYSTEM = "You are a helpful, friendly assistant running locally on this PC. Keep answers brief."
MODE_PROMPT = {"text": "Respond with text.", "interleaved": "Respond with interleaved text and audio."}
MAX_HISTORY = 24          # messages kept for context (a board turn is 4: request, tool call, result, answer)
MIN_RECORD_S = 0.4
BOARD_SIM = os.environ.get("LFM3_BOARD_SIM") == "1"     # tests: the simulated board instead of COM5


def describe_call(name: str, args: dict) -> str:
    if name == "draw_shape":
        return f"Drawing a {args.get('size', 'medium')} {args.get('shape', 'shape')} on the board (about 30 s)..."
    if name == "move_line":
        return f"Moving line {args.get('line')} {args.get('direction')}..."
    if name == "read_lines":
        return "Reading the lines..."
    if name == "lines_off":
        return "Switching the lines off..."
    return f"Using {name}..."


def summarize_call(name: str, args: dict, res: dict) -> str:
    if not isinstance(res, dict):
        return f"🛠 {name}: {res}"
    if "error" in res:
        return f"🛠 {name} failed: {str(res['error'])[:200]}"
    if name == "draw_shape":
        ok = "PASS" if res.get("passed") else "FAIL"
        if res.get("shape") == "circle":
            detail = f"closing gap {res.get('closure_gap_pct')}%, radius spread {res.get('radius_spread_pct')}%"
        else:
            detail = (f"corners {res.get('corner_angles')}, side ratio {res.get('side_ratio')}"
                      if res.get("corner_angles") else f"{res.get('corners_found', '?')} corners found")
        extra = f" ({res['problem']})" if res.get("problem") else ""
        return f"🛠 drew a {res.get('size')} {res.get('shape')}: {ok}, {detail}, {res.get('seconds')} s{extra}"
    if name == "move_line":
        key, unit = ("line1_duty_pct", "% duty") if res.get("line") == 1 else ("line2_rate_hz", " Hz")
        b, a = res.get("before", {}).get(key), res.get("after", {}).get(key)
        note = f" ({res['note']})" if res.get("note") else ""
        return f"🛠 line {res.get('line')} {res.get('direction')} {res.get('steps_done')} step(s): {b} → {a}{unit}{note}"
    if name == "read_lines":
        rest = res.get("rest") or {}
        return (f"🛠 line 1 duty {res.get('line1_duty_pct')}%, line 2 {res.get('line2_rate_hz')} Hz"
                + (f" (rest {rest.get('line1_duty_pct')}%, {rest.get('line2_rate_hz')} Hz)" if rest else ""))
    if name == "lines_off":
        return "🛠 lines off"
    return f"🛠 {name}: {str(res)[:200]}"


def single_instance_lock():
    import msvcrt
    f = open(LOGS / "app.lock", "w")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        return None
    return f


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.lm = None
        self.board = None             # BoardClient once started; False if it couldn't start
        self.memory = None            # PersistentHeldMemory once loaded; False if weights absent
        self.history: list[dict] = []
        self.jobs: queue.Queue = queue.Queue()
        self.ui: queue.Queue = queue.Queue()
        self.busy = True
        self.recording = False
        self.rec_chunks: list[np.ndarray] = []
        self.rec_stream = None
        self.rec_rate = 16_000
        self.rec_started = 0.0

        root.title("LFM3 Chat")
        if (HERE / "lfm3.ico").exists():
            try:
                root.iconbitmap(str(HERE / "lfm3.ico"))
            except tk.TclError:
                pass
        root.geometry("860x680")
        root.minsize(560, 420)
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        font = ("Segoe UI", 11)

        self.status = tk.StringVar(value="Loading the model, about 30 seconds...")
        ttk.Label(root, textvariable=self.status, anchor="w", padding=(10, 6)).pack(fill="x")

        self.view = ScrolledText(root, wrap="word", font=font, state="disabled", padx=10, pady=8,
                                 relief="flat", borderwidth=0)
        self.view.pack(fill="both", expand=True, padx=8)
        self.view.tag_configure("you", foreground="#1a5fb4", font=("Segoe UI Semibold", 11))
        self.view.tag_configure("bot", foreground="#26a269", font=("Segoe UI Semibold", 11))
        self.view.tag_configure("note", foreground="#77767b", font=("Segoe UI", 10, "italic"))

        opts = ttk.Frame(root, padding=(8, 6))
        opts.pack(fill="x")
        self.speak = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Speak replies", variable=self.speak).pack(side="left")
        self.show_heard = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Show what it heard", variable=self.show_heard).pack(side="left", padx=(12, 0))
        self.use_board = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Board tools", variable=self.use_board).pack(side="left", padx=(12, 0))
        self.use_mem = tk.BooleanVar(value=(HERE / "parts" / "held_state_question.safetensors").exists())
        ttk.Checkbutton(opts, text="Held memory", variable=self.use_mem).pack(side="left", padx=(12, 0))
        ttk.Label(opts, text="Mic:").pack(side="left", padx=(12, 4))
        self.mics = self._list_mics()
        self.mic = tk.StringVar(value=next(iter(self.mics), ""))
        ttk.Combobox(opts, textvariable=self.mic, values=list(self.mics), state="readonly",
                     width=28).pack(side="left")
        ttk.Button(opts, text="New chat", command=self.new_chat).pack(side="right")
        ttk.Button(opts, text="Stop audio", command=self.stop_audio).pack(side="right", padx=6)

        bottom = ttk.Frame(root, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        self.entry = tk.Text(bottom, height=3, font=font, wrap="word", relief="solid", borderwidth=1)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", self._on_enter)
        side = ttk.Frame(bottom)
        side.pack(side="right", padx=(8, 0))
        self.send_btn = ttk.Button(side, text="Send", command=self.send_text)
        self.send_btn.pack(fill="x")
        self.talk_btn = tk.Button(side, text="Hold to talk (F9)", font=("Segoe UI", 10), bg="#e8f0fe",
                                  relief="raised", padx=10, pady=6)
        self.talk_btn.pack(fill="x", pady=(6, 0))
        self.talk_btn.bind("<ButtonPress-1>", lambda e: self.start_rec())
        self.talk_btn.bind("<ButtonRelease-1>", lambda e: self.stop_rec())
        root.bind("<KeyPress-F9>", lambda e: self.start_rec())
        root.bind("<KeyRelease-F9>", lambda e: self.stop_rec())

        self._set_busy(True)
        threading.Thread(target=self._worker, daemon=True).start()
        self.jobs.put(self._load)
        root.after(50, self._pump)
        root.protocol("WM_DELETE_WINDOW", self.close)

    # ---- devices ------------------------------------------------------------------------------------
    def _list_mics(self) -> dict[str, int]:
        """MME input devices, default first, the board's Line In left out (it carries the circuit's lines)."""
        try:
            import sounddevice as sd
            mme = next(i for i, h in enumerate(sd.query_hostapis()) if "MME" in h["name"])
            default_in = sd.default.device[0]
            mics = {}
            for i, d in enumerate(sd.query_devices()):
                if d["hostapi"] != mme or d["max_input_channels"] < 1:
                    continue
                if "line in" in d["name"].lower() or "sound mapper" in d["name"].lower():
                    continue
                mics[d["name"]] = i
            order = sorted(mics.items(), key=lambda kv: kv[1] != default_in)
            return dict(order)
        except Exception as exc:
            log(f"mic list failed: {exc!r}")
            return {}

    # ---- worker thread ----------------------------------------------------------------------------------
    def _worker(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                job()
            except Exception as exc:
                log("job failed:\n" + traceback.format_exc())
                self.ui.put(("note", f"Error: {type(exc).__name__}: {exc}"))
                self.ui.put(("status", "Something went wrong (details in lfm3\\logs\\app.log)."))
            finally:
                self.ui.put(("idle", None))

    def _load(self):
        from lfm3_core import Lfm3
        t0 = time.perf_counter()
        self.lm = Lfm3().load()
        mem_note = ""
        if (HERE / "parts" / "held_state_question.safetensors").exists():
            try:
                from memory_store import PersistentHeldMemory
                self.memory = PersistentHeldMemory(self.lm)
                mem_note = f" | Held memory v{self.memory.version}"
                log(f"held memory loaded v{self.memory.version}")
            except Exception as exc:
                self.memory = False
                log(f"held memory load failed: {exc!r}")
        else:
            self.memory = False
        msg = f"Ready on {self.lm.device.upper()} ({self.lm.vram_gb():.1f} GB){mem_note}. Type, or hold F9 and speak."
        log(f"loaded in {time.perf_counter() - t0:.1f}s, vram {self.lm.vram_gb():.2f} GB")
        self.ui.put(("status", msg))

    # worker-thread methods: never touch Tk objects here; settings arrive as arguments
    def _board_client(self):
        if self.board is None:
            self.ui.put(("status", "Starting the board tools..."))
            try:
                from board_agent import BoardClient
                self.board = BoardClient(sim=BOARD_SIM)
                log(f"board tools: {[t['function']['name'] for t in self.board.tools]} sim={BOARD_SIM}")
            except Exception as exc:
                log("board tools failed:\n" + traceback.format_exc())
                self.ui.put(("note", f"Board tools couldn't start ({exc}); answering without them."))
                self.board = False
        return self.board or None

    def _board_reply(self, speak: bool):
        from board_agent import run_turn, trim_history
        self.ui.put(("status", "Thinking..."))
        r = run_turn(self.lm, trim_history(self.history, MAX_HISTORY), self.board,
                     on_call=lambda name, args: self.ui.put(("status", describe_call(name, args))))
        for name, args, res in r.calls:
            log(f"tool {name} {args} -> {str(res)[:300]}")
            self.ui.put(("note", summarize_call(name, args, res)))
        text = r.text or "Done."
        log(f"board reply calls={len(r.calls)} {r.seconds:.2f}s")
        self.history.extend(r.messages)          # tool calls and results stay in the conversation
        self.ui.put(("bot", text))
        if speak:
            self.ui.put(("status", "Speaking..."))
            spoken = self.lm.tts(text.replace(" ", " "))
            if spoken.audio is not None:
                self._play(spoken.audio)
        self.ui.put(("status", f"Ready. Last reply took {r.seconds:.1f} s."))

    def _reply(self, speak: bool, board: bool = False, use_mem: bool = False):
        if board and self._board_client() is not None:
            return self._board_reply(speak)
        mode = "interleaved" if speak else "text"
        from board_agent import trim_history
        plain = [m for m in self.history if m.get("role") != "tool" and "tool_calls" not in m]  # board tools off
        conv = [{"role": "system", "content": f"{SYSTEM} {MODE_PROMPT[mode]}"}] + trim_history(plain, MAX_HISTORY)
        self.ui.put(("status", "Thinking..."))
        if use_mem and self.memory:
            r = self.memory.generate_with_memory(conv, mode=mode, max_new_tokens=1024)
        else:
            r = self.lm.generate(conv, mode=mode, max_new_tokens=1024)
        log(f"reply mode={mode} mem={bool(use_mem and self.memory)} tokens={r.new_tokens} {r.seconds:.2f}s audio={r.audio_seconds:.1f}s")
        self.history.append({"role": "assistant", "content": r.text})
        self.ui.put(("bot", r.text or "(no text)"))
        if r.audio is not None and speak:
            self.ui.put(("status", f"Speaking ({r.audio_seconds:.0f} s). Reply took {r.seconds:.1f} s."))
            self._play(r.audio)
        self.ui.put(("status", f"Ready. Last reply took {r.seconds:.1f} s."))

    def _voice_turn(self, audio16k: np.ndarray, speak: bool, show_heard: bool, board: bool = False, use_mem: bool = False):
        from lfm3_core import Lfm3
        if show_heard:
            heard = self.lm.asr(audio16k, max_new_tokens=256).text
            self.ui.put(("you", f"🎤 {heard}" if heard else "🎤 (nothing heard)"))
        else:
            self.ui.put(("you", f"🎤 voice message, {len(audio16k) / 16000:.1f} s"))
        self.history.append({"role": "user", "content": [Lfm3.audio_part(audio16k)]})
        self._reply(speak, board, use_mem)

    def _play(self, audio: np.ndarray):
        import sounddevice as sd
        from lfm3_core import OUT_RATE
        sd.play(audio, OUT_RATE)
        sd.wait()

    # ---- UI-thread side ---------------------------------------------------------------------------------
    def _pump(self):
        try:
            while True:
                kind, payload = self.ui.get_nowait()
                if kind == "status":
                    self.status.set(payload)
                elif kind == "idle":
                    self._set_busy(False)
                elif kind in ("you", "bot", "note"):
                    self._add(kind, payload)
        except queue.Empty:
            pass
        if self.recording:
            self.status.set(f"Listening... {time.perf_counter() - self.rec_started:.1f} s (let go to send)")
        self.root.after(50, self._pump)

    def _add(self, who: str, text: str):
        self.view.configure(state="normal")
        if who == "note":
            self.view.insert("end", text + "\n\n", "note")
        else:
            self.view.insert("end", "You: " if who == "you" else "LFM3: ", who)
            self.view.insert("end", text + "\n\n")
        self.view.configure(state="disabled")
        self.view.see("end")

    def _set_busy(self, busy: bool):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.send_btn.configure(state=state)
        self.talk_btn.configure(state=state)

    def _on_enter(self, event):
        if event.state & 0x0001:      # Shift+Enter: new line
            return None
        self.send_text()
        return "break"

    def send_text(self):
        text = self.entry.get("1.0", "end").strip()
        if not text or self.busy or self.lm is None:
            return
        self.entry.delete("1.0", "end")
        self._add("you", text)
        self.history.append({"role": "user", "content": text})
        self._set_busy(True)
        speak, board, use_mem = self.speak.get(), self.use_board.get(), self.use_mem.get()
        self.jobs.put(lambda: self._reply(speak, board, use_mem))

    def start_rec(self):
        if self.recording or self.busy or self.lm is None:
            return
        import sounddevice as sd
        dev = self.mics.get(self.mic.get())
        try:
            info = sd.query_devices(dev, "input")
            self.rec_rate = int(info["default_samplerate"])
            self.rec_chunks = []
            self.rec_stream = sd.InputStream(device=dev, channels=1, samplerate=self.rec_rate, dtype="float32",
                                             callback=lambda data, *_: self.rec_chunks.append(data.copy()))
            self.rec_stream.start()
        except Exception as exc:
            log("mic open failed:\n" + traceback.format_exc())
            self.status.set(f"Could not open the microphone: {exc}")
            return
        self.recording = True
        self.rec_started = time.perf_counter()
        self.talk_btn.configure(relief="sunken", bg="#fde2e1", text="Listening... let go to send")

    def stop_rec(self):
        if not self.recording:
            return
        self.recording = False
        self.talk_btn.configure(relief="raised", bg="#e8f0fe", text="Hold to talk (F9)")
        try:
            self.rec_stream.stop()
            self.rec_stream.close()
        finally:
            self.rec_stream = None
        if not self.rec_chunks:
            self.status.set("Nothing recorded. Check the mic choice.")
            return
        audio = np.concatenate(self.rec_chunks)[:, 0]
        seconds = len(audio) / self.rec_rate
        if seconds < MIN_RECORD_S:
            self.status.set("Too short. Hold the button (or F9) while you speak.")
            return
        if float(np.abs(audio).max()) < 1e-3:
            self.status.set("The mic gave silence. Check the mic choice or that it isn't muted.")
            return
        from lfm3_core import to_16k
        audio16k = to_16k(audio, self.rec_rate)
        self._set_busy(True)
        self.status.set("Listening done. Thinking...")
        speak, show, board, use_mem = self.speak.get(), self.show_heard.get(), self.use_board.get(), self.use_mem.get()
        self.jobs.put(lambda: self._voice_turn(audio16k, speak, show, board, use_mem))

    def stop_audio(self):
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def new_chat(self):
        if self.busy:
            return
        old_hist = list(self.history)
        self.history.clear()
        self.view.configure(state="normal")
        self.view.delete("1.0", "end")
        self.view.configure(state="disabled")
        if self.use_mem.get() and self.memory and old_hist:
            self._set_busy(True)
            self.status.set("Committing session to held-state memory (no transcript saved)...")
            def _commit():
                info = self.memory.commit_session(old_hist)
                log(f"held memory commit: {info}")
                if info.get("committed"):
                    self.ui.put(("note", f"🧠 Committed session to held-state memory v{info['version']} (mean gate {info['mean_gate']}; transcript wiped)."))
                    self.ui.put(("status", f"New chat (held memory v{info['version']}). Ready."))
                else:
                    self.ui.put(("status", "New chat. Ready."))
            self.jobs.put(_commit)
        else:
            self.status.set("New chat. Ready.")

    def close(self):
        self.stop_audio()
        if self.board:
            try:
                self.board.close()       # the server exits and switches the lines off
            except Exception:
                pass
        self.jobs.put(None)
        self.root.destroy()


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    lock = single_instance_lock()
    root = tk.Tk()
    if lock is None:
        root.withdraw()
        messagebox.showinfo("LFM3 Chat", "LFM3 Chat is already open.")
        return
    log("app start")
    App(root)
    root.mainloop()
    log("app closed")


if __name__ == "__main__":
    main()
