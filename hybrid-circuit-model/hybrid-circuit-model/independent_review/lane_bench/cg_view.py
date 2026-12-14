"""Local Tk viewer of one M3 v2c R1 state. No saved transcripts or external services."""
import argparse
import gc
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FIELDS = ("Dog", "Cat", "Sister", "Best friend", "Teacher", "Colour", "Food", "Town")
EXAMPLES = (("Tell", "My dog's name is Rex."),
            ("Ask", "What is my dog's name?"),
            ("Correct", "No, my dog's name is Max."),
            ("Rephrase", "What's my dog's name again?"),
            ("Unknown", "What is my cat's name?"))
BG, PAPER, INK = "#eff3f4", "#ffffff", "#172f39"
SOFT, LINE, LIGHT = "#47616c", "#d5e0e3", "#e5f4ef"
TEAL, ACTIVE = "#006857", "#004d41"


def words(session):
    """Read a copy of the stored codes. A missing stop or invalid code is visible."""
    st = session.st.st
    alphabet = {tuple(v): c for v, c in zip(session.core.code.tolist(), session.vocab.chars)}
    found = []
    for present, cells in zip(st["filled"][0].tolist(), st["charges"][0].tolist()):
        if not present:
            found.append(None)
            continue
        letters = []
        for cell in cells:
            ch = alphabet.get(tuple(cell))
            if ch == ".":
                break
            if ch is None or not ch.isalpha():
                letters = []
                break
            letters.append(ch)
        else:
            letters = []
        found.append("".join(letters) or "[invalid]")
    return tuple(found)


def exchange(session, text, gap=None):
    # Same framing and sampler as cg_chat.Conversation.ask. Only observe the
    # address before generating, since the closing newline clears the read.
    import torch
    from cg_chat import rm, stream
    from cg_session_probe import WatchReply
    with torch.no_grad():
        if session.last is None:
            rm.feed_question(session.st, session.vocab, [text], session.dev, 0)
        else:
            seconds = time.monotonic() - session.last if gap is None else gap
            ticks = max(0, round(seconds / stream.talk.CHAR_S))
            rm.next_turn(session.st, session.vocab, [text], session.dev, ticks)
        field = int(session.st.st["active"][0])
        monitor = WatchReply(session.st)
        reply, done = rm.say(monitor, session.vocab, session.dev, session.generator)[0]
        session.last = time.monotonic()
    return reply if done else reply + " ...", field, bool(monitor.fired[0])


def read_label(field, stored, fired):
    name = "—" if field < 0 else FIELDS[field] + (" (empty)" if stored[field] is None else "")
    signal = "—" if fired is None else ("Fired" if fired else "Did not fire")
    return f"Last read    {name}\nSpelling      {signal}"


def observe(session, check):
    if check:
        import torch
        prior = {k: v.clone() for k, v in session.st.st.items()}
        rng = session.generator.get_state().clone()
    result = words(session)
    if check:
        assert all(torch.equal(prior[k], v) for k, v in session.st.st.items())
        assert torch.equal(rng, session.generator.get_state())
    return result


def worker(tasks, events, args):
    """Own the single model in one thread. The drawing thread sees only snapshots."""
    try:
        import torch
        from cg_chat import Conversation, setup
        dev = setup(args)
        model = Conversation("r1", args.seed, dev, dev == "cuda")
        if args.check:
            empty = {k: v.clone() for k, v in model.st.st.items()}
        events.put(("ready", dev, -1, observe(model, args.check), None))
        while True:
            command, text = tasks.get()
            reply, field, fired = "", -1, None
            if command == "close":
                return
            if command == "ask":
                reply, field, fired = exchange(model, text, 1. if args.check else None)
            elif command == "restart":
                if args.check:
                    old = {k: v.clone() for k, v in model.st.st.items()}
                model.restart()
                if args.check:
                    assert all(torch.equal((old if k in model.keep else empty)[k], v)
                               for k, v in model.st.st.items())
            elif command == "clear":
                model.clear()
                if args.check:
                    assert all(torch.equal(empty[k], v) for k, v in model.st.st.items())
            else:
                raise ValueError("Unknown action")
            events.put((command, reply, field, observe(model, args.check), fired))
    except Exception as exc:
        # Never log the input, file paths or generated text.
        events.put(("error", type(exc).__name__, -1, (), None))


def label(parent, text, size=10, color=INK, bg=PAPER, bold=False, **kw):
    return tk.Label(parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"),
                    fg=color, bg=bg, bd=0, highlightthickness=0, **kw)


def action(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, cursor="hand2", relief="flat",
                     bd=0, highlightthickness=1, highlightbackground=LINE, highlightcolor=TEAL,
                     foreground=PAPER if primary else TEAL, background=TEAL if primary else LIGHT,
                     activeforeground=PAPER if primary else ACTIVE,
                     activebackground=ACTIVE if primary else "#c9e8df",
                     disabledforeground="#83979a", font=("Segoe UI", 10, "bold"),
                     padx=11, pady=6, takefocus=True)


class View:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.tasks, self.events = queue.Queue(), queue.Queue()
        self.closed, self.error, self.last = False, None, None
        self.events_seen = 0
        self.thread = threading.Thread(target=worker, args=(self.tasks, self.events, args))
        root.title("Circuit memory   ·   M3 v2c")
        root.configure(bg=BG)
        # Tk measures points at the active screen density.
        scale = max(1., root.winfo_fpixels("1i") / 96.)
        self.minimum = (round(840 * scale), round(570 * scale))
        width, height = self.minimum if args.check else (round(980 * scale), round(670 * scale))
        width = min(width, root.winfo_screenwidth() - 30)
        height = min(height, root.winfo_screenheight() - 90)
        root.geometry(f"{width}x{height}")
        root.minsize(min(self.minimum[0], width), min(self.minimum[1], height))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.header = head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=22, pady=(14, 12))
        label(head, "Circuit memory", 19, INK, BG, True).pack(side="left")
        label(head, f"M3 v2c   /   R1   /   seed {args.seed}", 10, SOFT, BG).pack(side="left", padx=14)
        self.status = label(head, "Starting locally…", 10, TEAL, BG, True)
        self.status.pack(side="right")

        self.foot = foot = tk.Frame(root, bg=BG)
        foot.pack(side="bottom", fill="x", padx=22, pady=(9, 13))
        label(foot, "Local experiment   ·   Answers can be wrong   ·   No transcript saved   ·   "
              "Closing clears the session", 9, SOFT, BG).pack(side="left")

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=20)
        self.panel = side = tk.Frame(body, bg=PAPER, padx=15, pady=13)
        side.pack(side="right", fill="y", padx=(13, 0))
        self.left = left = tk.Frame(body, bg=PAPER, padx=14, pady=13)
        left.pack(side="left", fill="both", expand=True)
        label(side, "Inside the circuit", 13, INK, PAPER, True).pack(anchor="w")
        label(side, "One word per field, up to 16 letters", 9, SOFT).pack(anchor="w", pady=(2, 10))
        self.grid = grid = tk.Frame(side, bg=PAPER)
        grid.pack(fill="both", expand=True)
        self.fields = []
        for i, name in enumerate(FIELDS):
            grid.rowconfigure(i, weight=1)
            key = label(grid, name, 10, SOFT, anchor="w", padx=5)
            val = label(grid, "—", 10, INK, bold=True, anchor="e", padx=5)
            key.grid(row=i, column=0, sticky="nsew")
            val.grid(row=i, column=1, sticky="nsew")
            self.fields.append((key, val))
        grid.columnconfigure(1, weight=1, minsize=round(175 * scale))
        self.selection = label(side, read_label(-1, (), None), 10, TEAL, LIGHT, True,
                               justify="left", anchor="w", padx=9, pady=7)
        self.selection.pack(fill="x", pady=(10, 7))
        self.restart = action(side, "Reset, keep memory", lambda: self.submit("restart"))
        self.clear = action(side, "Clear all", lambda: self.submit("clear"))
        self.restart.pack(fill="x", pady=(3, 4))
        self.clear.pack(fill="x")

        label(left, "Conversation", 13, INK, PAPER, True).pack(anchor="w")
        label(left, "Choose an example below or type your own message.", 9, SOFT).pack(anchor="w", pady=(2, 7))
        self.composer = bottom = tk.Frame(left, bg=PAPER)
        bottom.pack(side="bottom", fill="x", pady=(8, 0))
        self.send = action(bottom, "Send", self.ask, True)
        self.send.pack(side="right", padx=(9, 0))
        self.entry = tk.Entry(bottom, font=("Segoe UI", 11), bg=BG, fg=INK, relief="flat",
                              highlightthickness=1, highlightcolor=TEAL, highlightbackground=LINE,
                              insertbackground=TEAL, width=12)
        self.entry.pack(fill="both", expand=True, side="left", ipady=6, padx=1)
        self.entry.bind("<Return>", lambda event: self.ask())
        self.row = row = tk.Frame(left, bg=PAPER)
        row.pack(side="bottom", fill="x", pady=(8, 0))
        self.examples = []
        for title, message in EXAMPLES:
            b = action(row, title, lambda s=message: self.fill(s))
            b.configure(font=("Segoe UI", 9), padx=7, pady=4)
            b.pack(side="left", padx=(0, 5))
            self.examples.append(b)

        transcript = tk.Frame(left, bg=PAPER)
        transcript.pack(fill="both", expand=True)
        scroll = tk.Scrollbar(transcript)
        self.log = tk.Text(transcript, wrap="word", state="disabled", bg=PAPER, fg=INK,
                           height=3, width=20, relief="flat", font=("Segoe UI", 11),
                           cursor="arrow", yscrollcommand=scroll.set, padx=2, exportselection=False)
        scroll.configure(command=self.log.yview)
        scroll.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        for role, color in (("You", SOFT), ("Circuit", TEAL)):
            self.log.tag_configure(role, font=("Segoe UI", 9, "bold"), foreground=color, spacing1=7)
        self.log.tag_configure("note", foreground=SOFT, font=("Segoe UI", 10, "italic"), spacing1=7)
        self.lock(True)
        self.thread.start()
        self.timer = root.after(25, self.poll)

    def lock(self, busy):
        self.busy = busy
        for w in (self.entry, self.send, self.clear, self.restart, *self.examples):
            w.configure(state="disabled" if busy else "normal")
        if not busy:
            self.entry.focus_set()

    def fill(self, text):
        if self.busy:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self.entry.focus_set()
        self.entry.icursor("end")

    def append(self, role, text):
        self.log.configure(state="normal")
        if role:
            self.log.insert("end", role + "\n", role)
            self.log.insert("end", text + "\n")
        else:
            self.log.insert("end", text + "\n", "note")
        self.log.configure(state="disabled")
        self.log.see("end")

    def ask(self):
        text = self.entry.get().strip()
        if self.busy or not text:
            return
        self.entry.delete(0, "end")
        self.append("You", text)
        self.submit("ask", text)

    def submit(self, command, text=""):
        if self.busy:
            return
        if command == "clear":
            self.entry.delete(0, "end")
        self.lock(True)
        self.status.configure(text="Thinking…" if command == "ask" else "Resetting…")
        self.tasks.put((command, text))

    def poll(self):
        try:
            event = self.events.get_nowait()
        except queue.Empty:
            event = None
        if event:
            tag, text, read, stored, fired = event
            if tag == "error":
                self.error = text
                self.status.configure(text="Could not continue")
                if not self.args.check:
                    messagebox.showerror("Circuit memory",
                                         f"The local circuit stopped ({text}).\n"
                                         "Check the R1 weights, Python environment and free GPU memory. "
                                         "See the chat README for setup.", parent=self.root)
                return
            self.last = event
            self.events_seen += 1
            if tag == "ready":
                self.device = "GPU" if text == "cuda" else "CPU"
            elif tag == "ask":
                self.append("Circuit", text)
            elif tag == "restart":
                self.append(None, "Reset the conversation state and kept the memory cells.")
            elif tag == "clear":
                self.log.configure(state="normal")
                self.log.delete("1.0", "end")
                self.log.configure(state="disabled")
            for i, (key, val) in enumerate(self.fields):
                bg = LIGHT if i == read else PAPER
                key.configure(bg=bg)
                val.configure(text=stored[i] or "—", bg=bg, fg=TEAL if stored[i] else SOFT)
            self.selection.configure(text=read_label(read, stored, fired))
            self.status.configure(text="Ready   ·   local " + self.device)
            self.lock(False)
        self.timer = self.root.after(25, self.poll)

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.after_cancel(self.timer)
            self.tasks.put(("close", ""))
            self.root.destroy()


def wait_for(view):
    limit = time.monotonic() + 120
    def on_tick():
        if view.busy and view.error is None and time.monotonic() < limit:
            view.root.after(25, on_tick)
        else:
            view.root.quit()
    view.root.after(25, on_tick)
    view.root.mainloop()
    if view.error:
        raise RuntimeError(view.error)
    if view.busy:
        raise TimeoutError("UI test")
    view.root.update_idletasks()


def verify_gui(args):
    """Four fixed prompts on the regular controls. No screenshots or recordings."""
    start = time.monotonic()
    root = tk.Tk()
    root.withdraw()
    view = View(root, args)
    replies, reads, stored, signals = [], [], [], []
    try:
        wait_for(view)
        assert view.last[0] == "ready" and all(x is None for x in view.last[3])
        assert read_label(-1, (), False) == "Last read    —\nSpelling      Did not fire"
        assert read_label(0, ("Rex",), False) == "Last read    Dog\nSpelling      Did not fire"
        assert read_label(0, ("Max",), True) == "Last read    Dog\nSpelling      Fired"
        assert read_label(1, (None, None), False) == "Last read    Cat (empty)\nSpelling      Did not fire"
        assert all(v.cget("text") == "—" for _, v in view.fields)
        left = max(view.row.winfo_reqwidth(), view.composer.winfo_reqwidth(),
                   *(w.winfo_reqwidth() for w in view.left.winfo_children() if w.winfo_class() == "Label"))
        needed = (max(left + 28 + view.panel.winfo_reqwidth() + 53, view.header.winfo_reqwidth() + 44),
                  max(view.panel.winfo_reqheight(), view.left.winfo_reqheight()) +
                  view.header.winfo_reqheight() + 26 + 22 + view.foot.winfo_reqheight())
        assert all(x <= y for x, y in zip(needed, view.minimum)), (needed, view.minimum)
        for i, which in enumerate((0, 1, 2, 1)):
            if i == 3:
                prior = view.last[3]
                view.restart.invoke()
                assert view.busy
                wait_for(view)
                assert view.last[0] == "restart" and view.last[3] == prior
                assert view.selection.cget("text") == read_label(-1, (), None)
            n = view.events_seen
            view.examples[which].invoke()
            assert view.entry.get() == EXAMPLES[which][1] and view.events_seen == n and not view.busy
            view.send.invoke()
            assert view.busy and all(w.cget("state") == "disabled" for w in (
                view.entry, view.clear, view.send, view.restart, *view.examples))
            wait_for(view)
            assert view.last[0] == "ask"
            _, answer, field, snapshot, fired = view.last
            assert type(fired) is bool
            assert all(v.cget("text") == (x or "—") for (_, v), x in zip(view.fields, snapshot))
            assert view.selection.cget("text") == read_label(field, snapshot, fired)
            assert view.log.get("1.0", "end-1c").endswith("Circuit\n" + answer + "\n")
            replies.append(answer)
            reads.append(field)
            stored.append(snapshot[0])
            signals.append(fired)
        view.fill("unsent")
        view.clear.invoke()
        wait_for(view)
        assert view.last[0] == "clear" and all(x is None for x in view.last[3])
        assert view.selection.cget("text") == read_label(-1, (), None)
        assert all(v.cget("text") == "—" for _, v in view.fields)
        assert not view.entry.get() and not view.log.get("1.0", "end-1c")
    finally:
        view.close()
        view.thread.join(timeout=20)
        assert not view.thread.is_alive()
    assert view.closed
    del view, root
    gc.collect()

    # Load the reference only after the first worker exits.
    from cg_chat import Conversation, setup
    dev = setup(args)
    session = Conversation("r1", args.seed, dev, dev == "cuda")
    ref = []
    for i, which in enumerate((0, 1, 2, 1)):
        if i == 3:
            session.restart()
        ref.append(session.ask(EXAMPLES[which][1], gap=1.))
    assert replies == ref
    assert stored == ["Rex", "Rex", "Max", "Max"]
    return dict(seed=args.seed, replies=len(replies), same_replies=replies == ref,
                displayed_words=True, dog_reads=int(reads[1] == 0) + int(reads[3] == 0),
                spelling_labels=True, question_signals=int(signals[1]) + int(signals[3]),
                observer_unchanged=True, restart=True, clear=True, controls=True,
                seconds=round(time.monotonic() - start, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    a = ap.parse_args()
    if a.check:
        rows = []
        for a.seed in (1, 2, 3):
            rows.append(verify_gui(a))
            print(rows[-1], flush=True)
        from cg_native_facts import write_json
        write_json(dict(variant="r1", seeds=rows), HERE / "results" / "cg_chat" / "viewer_signal.json")
        return
    root = tk.Tk()
    app = View(root, a)
    try:
        root.mainloop()
    finally:
        app.close()
        app.thread.join()


if __name__ == "__main__":
    main()
