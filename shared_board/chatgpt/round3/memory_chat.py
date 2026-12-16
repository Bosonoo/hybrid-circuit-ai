"""Private dialogue window. Exposes the sensory translation for inspection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from memory_session import DEFAULT, TAGS, Session, standard as clean, trace, PATHS
from local_chat import display

INK, PALE, MUTED = "#13353A", "#F3F5F1", "#526D70"
SEA, DEEP, MINT, RULE = "#096760", "#102C34", "#78E6C9", "#D2DDD8"
WHITE, ACCENT = "#FFFFFF", "#FBBE73"
SAMPLES = (
    ("Teach a name", "My dog's name is Velindra."),
    ("Ask about it", "What was my dog called?"),
    ("Correct a fact", "Actually, my dog's name is Tarnovia."),
    ("Plan a picture", "My picture is a small right square going up."),
    ("Follow up", "Please say that name."),
    ("Draw from memory", "Draw my picture."),
)


class Window:
    def __init__(self, root, model):
        import tkinter as tk
        self.root, self.model = root, model
        self.tk = tk
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.path = ()
        root.title("Circuit • Names and pen")
        root.configure(bg=PALE)
        root.minsize(776, 570)
        root.geometry(f"{min(1080, int(.94*root.winfo_screenwidth()))}x{min(744, int(.88*root.winfo_screenheight()))}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.actions = []

        def button(where, label, command, primary=False, left=False):
            visible = tk.Button(where, text=label, command=command, bg=SEA if primary else WHITE,
                                relief="flat", fg=WHITE if primary else SEA, font=("Segoe UI", 10, "bold"),
                                activeforeground=DEEP, activebackground="#DAF2EC", padx=14, pady=6,
                                highlightthickness=0, bd=0, cursor="hand2", anchor="w" if left else "center")
            self.actions.append(visible)
            return visible

        top = tk.Frame(root, bg=DEEP, padx=20, pady=14)
        top.pack(fill="x")
        tk.Label(top, text="Circuit", font=("Segoe UI", 17, "bold"), fg=MINT, bg=DEEP).pack(side="left")
        tk.Label(top, text="  /   Names and pen", font=("Segoe UI", 12), fg=WHITE, bg=DEEP).pack(side="left")
        tk.Label(top, text=f"LOCAL    •    v1.1 + {model.layer}    /    {model.tag}", font=("Segoe UI", 9, "bold"),
                 fg="#C5DBDB", bg=DEEP).pack(side="right")
        bottom = tk.Frame(root, bg=PALE, padx=19, pady=8)
        bottom.pack(side="bottom", fill="x")
        self.info = tk.StringVar(value="Try dog, cat, sister, brother, teacher or friend. Use single names up to 12 letters.")
        tk.Label(bottom, textvariable=self.info, bg=PALE, fg=MUTED, anchor="w", justify="left",
                 wraplength=725, font=("Segoe UI", 10)).pack(fill="x")
        content = tk.Frame(root, bg=PALE)
        content.pack(fill="both", expand=True, padx=17, pady=(14, 0))
        pane = tk.Frame(content, bg=PALE, width=256)
        pane.pack(fill="y", side="right", padx=(17, 0))
        pane.pack_propagate(False)
        head = tk.Frame(pane, bg=DEEP, padx=12, pady=9)
        head.pack(fill="x")
        tk.Label(head, text="PEN OUTPUT", bg=DEEP, fg=MINT, font=("Segoe UI", 9, "bold")).pack(side="left")
        self.pen = tk.StringVar(value="No steps yet")
        tk.Label(head, textvariable=self.pen, bg=DEEP, fg=WHITE, font=("Segoe UI", 9)).pack(side="right")
        examples = tk.Frame(pane, bg=PALE)
        examples.pack(side="bottom", fill="x")
        tk.Label(examples, text="TRY A MESSAGE", fg=MUTED, bg=PALE, anchor="w", pady=9,
                 font=("Segoe UI", 9, "bold")).pack(fill="x")
        for title, words in SAMPLES:
            button(examples, title, lambda w=words: self.insert(w), left=True).pack(fill="x", pady=(0, 3))
        self.board = tk.Canvas(pane, bg=DEEP, highlightthickness=0)
        self.board.pack(fill="both", expand=True)
        self.board.bind("<Configure>", lambda _: display(self.board, self.path))
        left = tk.Frame(content, bg=WHITE, highlightthickness=1, highlightbackground=RULE)
        left.pack(fill="both", expand=True)
        controls = tk.Frame(left, bg=WHITE, padx=4, pady=4)
        controls.pack(fill="x")
        for key, action in [("New", "clear"), ("Save", "save"), ("Resume latest", "latest")]:
            button(controls, key, lambda op=action: self.control(op)).pack(side="left")
        tk.Frame(left, bg=RULE, height=1).pack(fill="x")
        low = tk.Frame(left, bg=WHITE, padx=14, pady=13)
        low.pack(side="bottom", fill="x")
        self.sendbtn = button(low, "Send", self.send, primary=True)
        self.sendbtn.pack(side="right", padx=(9, 0))
        self.entry = tk.Entry(low, font=("Segoe UI", 12), bg=PALE, fg=INK, insertbackground=SEA,
                              relief="flat", highlightthickness=1, highlightcolor=SEA, highlightbackground=RULE)
        self.entry.pack(fill="both", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda _: self.send())
        self.entry.bind("<Control-a>", self.select_all)
        self.entry.focus_set()
        tk.Frame(left, bg=RULE, height=1).pack(side="bottom", fill="x")
        scroll = tk.Scrollbar(left)
        scroll.pack(side="right", fill="y")
        self.log = tk.Text(left, wrap="word", bg=WHITE, fg=INK, bd=0, relief="flat", padx=19, pady=14,
                           state="disabled", cursor="arrow", width=25, height=7, font=("Segoe UI", 12),
                           yscrollcommand=scroll.set)
        self.log.pack(fill="both", expand=True)
        scroll.config(command=self.log.yview)
        for label, fg in [("You", MUTED), ("Heard", MUTED), ("Circuit", SEA), ("Interface", "#89501E")]:
            self.log.tag_configure(label, foreground=fg, font=("Segoe UI", 9, "bold"), spacing1=8, spacing3=2)
        self.log.tag_configure("message", spacing3=9, spacing2=2)
        self.log.tag_configure("stimulus", foreground=MUTED, font=("Segoe UI",10), spacing3=8)
        self.write("Interface", "Try the examples in order. Edit any name, then press Enter. The grey text shows how the learned input changed your message.")
        self.write("Interface", "Save keeps only the model state locally. Resume replaces the session and clears this view. Names can be readable in the saved file.")

    def select_all(self, event):
        self.entry.selection_range(0, "end")
        return "break"

    def insert(self, q):
        self.entry.delete(0, "end")
        self.entry.insert(0, q)
        self.entry.focus_set()

    def write(self, who, what):
        self.log.configure(state="normal")
        self.log.insert("end", who.upper()+"\n", who)
        self.log.insert("end", what+"\n", "stimulus" if who=="Heard" else "message")
        self.log.configure(state="disabled")
        self.log.see("end")

    def busy(self, flag):
        for widget in self.actions:
            widget.configure(state="disabled" if flag else "normal")

    def send(self):
        if self.pending is not None:
            return
        try:
            q = clean(self.entry.get())
        except ValueError as exc:
            self.info.set(str(exc))
            return
        self.insert("")
        self.last_question = q
        self.write("You", q)
        self.busy(True)
        self.info.set("Generating the next character…")
        self.pending = self.thread.submit(self.model.reply, q)
        self.root.after(24, self.collect)

    def collect(self):
        if not self.pending.done():
            self.root.after(24, self.collect)
            return
        result, self.pending = self.pending, None
        self.busy(False)
        try:
            reply, capped, heard = result.result()
        except Exception:
            self.info.set("Generation failed. Start a new session or resume a saved one.")
            return
        if heard != self.last_question:
            self.write("Heard", heard)
        self.write("Circuit", reply)
        line = trace(reply)
        if line:
            self.path = line
            display(self.board, line)
            self.pen.set(f"{len(line)-1} steps")
        self.info.set("Stopped at the 96-character limit." if capped else
                      "Ready. The panel keeps the last drawing. Saved states may contain sensitive information.")
        self.entry.focus_set()

    def control(self, name):
        if self.pending is not None:
            return
        try:
            if name == "save":
                path = self.model.save()
                self.info.set("Saved locally   •   "+path.name)
                return
            if name == "clear":
                self.model.clear()
                note = "Fresh circuit state. Earlier saved states are unchanged."
            else:
                path = self.model.latest()
                note = "Resumed from "+path.name+". The visible conversation starts here."
        except (ValueError, OSError) as exc:
            self.info.set(str(exc) if isinstance(exc, ValueError) else "Could not access the local private folder.")
            return
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.write("Interface", note)
        self.path = ()
        self.pen.set("No steps yet")
        self.info.set("Ready for your next message.")
        self.insert("")
        display(self.board, ())

    def close(self):
        self.thread.shutdown(wait=False)
        self.root.destroy()


def console(model):
    print("Local circuit", model.tag, "  /  :new   :save   :open   :quit")
    while True:
        try:
            q = input("> ")
        except (KeyboardInterrupt, EOFError):
            break
        try:
            if q == ":quit":
                break
            if q == ":new":
                model.clear()
                print("New state")
            elif q == ":save":
                print("Saved", model.save().name)
            elif q == ":open":
                print("Resumed", model.latest().name)
            else:
                reply, cap, heard = model.reply(q)
                if heard != q:
                    print("Heard   ", heard)
                print(reply)
                if cap:
                    print("Reached character limit.")
        except (OSError, ValueError) as exc:
            print(str(exc))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--layer", default="Z", choices=PATHS)
    cli.add_argument("--model", default=DEFAULT, choices=TAGS)
    cli.add_argument("--console", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        model = Session(args.model, layer=args.layer)
    except (OSError, ValueError):
        sys.exit("Private run3 archive or input and spelling weights unavailable. See the Names and Pen guide.")
    if args.console:
        console(model)
    else:
        import tkinter as tk
        root = tk.Tk()
        if args.check:
            root.withdraw()
        view = Window(root, model)
        if args.check:
            from memory_smoke import controls
            controls(view)
        else:
            root.mainloop()


if __name__ == "__main__":
    main()
