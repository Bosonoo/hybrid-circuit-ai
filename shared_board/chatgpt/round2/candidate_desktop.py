"""The local B1 companion. All input to the model is explicit.

The Tk app handles its own pixels, release events, text field, and version
choices. It does not read the screen or control any other program.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import pickle
import re
import tkinter as tk
from tkinter import messagebox
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from demo import Window,INK,GREEN,WHITE,SOFT,ORANGE,button,smoke
from candidate_model import Desk,WORK,NAMES,check_file
from board_view import Board
from contact_panel import Panel
from train import setup

DEFAULT = WORK/"preview"/"B1"
COLOURS = ("red","green","blue")
EXAMPLES = {
    "Meeting someone":("Hello!","My name is Nola.","My dog is called Kova.",
                        "My cat is called Pipa.","My dog is here.","Can you greet both of us?",
                        "What can we do together?","Let's sing.","Can my pet join in?",
                        "What about my other pet?","Which pet was here with me?","See you later!"),
    "Correcting a fact":("My dog is called Kova.","What is my dog called?","Actually, it's Luma.",
                         "What is my dog called?","What is my cat called?"),
    "Drawing on paper":("Draw a heart.","Draw a star above a heart.","Draw a house, a tree and a sun.",
                         "Draw a boat, a flower and a cloud."),
    "Changing a picture":("Add a boat.","Add a flower.","Add a cloud.","If there's a boat, add a tree.",
                           "What are we going to draw?","Draw it."),
    "On the buttons":("Point to red.","Click the blue button.","Move to green without clicking.",
                       "My favourite colour is red.","No, my favourite colour is green.",
                       "Go to my favourite colour.","What is my favourite colour?"),
    "Following a name":("Nipa means Leko.","Leko means Vuma.","Vuma means blue.",
                         "What colour does Nipa mean?","Go to Nipa."),
    "Playing a game":("Start on red.","Take a step.","Turn around.","Take a step.",
                      "What colour are we on?","Show me where we are."),
}
HINTS = dict(paper="The ring shows the hand. A new message can interrupt a drawing.",
             spots="Three spots. Ask the model to point to a colour.",
             guide="Drag a single curve here and release. The dark mark shows the start.",
             buttons="Ask for a click or a point. No control has been clicked yet.")


class LocalBoard(Board):
    """Three real canvas controls, projected at 3x for human viewing."""
    def __init__(self,agent,panel):
        self.panel = panel
        super().__init__(agent)

    def clear(self,mode):
        self.panel.held = None
        self.presses,self.releases = 0,[]
        super().clear(mode)
        if mode=="buttons":
            points = []
            for _ in range(3):
                while True:
                    p = self.rng.integers(8,56,size=2)*2
                    if all(np.linalg.norm(p-q)>36. for q in points):
                        points.append(p)
                        break
            self.centres = np.array(points)
            styles = self.rng.permutation(4)[:3]
            image = self.panel.set_up(self.centres,styles)
            self.raster = image
            self.lit = torch.tensor(image).float().unsqueeze(0)/255.

    def image(self):
        return self.lit if self.mode=="buttons" else super().image()

    def pixels(self):
        if self.mode=="buttons":
            return b"P6\n128 128\n255\n"+self.raster.tobytes()
        return super().pixels()

    def advance(self,n=1):
        if self.mode!="buttons":
            return super().advance(n)
        for _ in range(n):
            self.pos,z = self.device.tick(self.pos,self.image())
            value = bool(z[0])
            if value!=self.contact:
                point = self.pos[0].tolist()
                if value:
                    self.presses += 1
                    self.panel.press(point)
                else:
                    self.releases.append(self.panel.release(point))
            self.contact = value
            self.ticks += 1


class CompanionWindow(Window):
    def __init__(self,root,agent,original,version="Original"):
        # This 1:1 canvas hosts the Tk controls. The visible canvas shows
        # their enlarged pixels and a cursor overlay for the viewer only.
        host = tk.Canvas(root,width=128,height=128,highlightthickness=0,
                         borderwidth=0,background="black")
        self.panel = Panel(root,host)
        self.original,self.version = original,version
        super().__init__(root,agent,agent.name,"B1")
        self.folder = DEFAULT/"versions"/self.name
        self.seen = 0
        self.speed()
        row = self.buttons["spots"].master
        self.buttons["buttons"] = b = button(row,"Buttons",lambda:self.change("buttons"))
        b.pack(side="left",before=self.buttons["guide"],padx=(0,5))
        self.keep = tk.BooleanVar(master=root,value=False)
        self.menu()
        self.reset_text("Type your own message or choose a line from Examples. You can edit it before sending. "
                        "Use the Day menu to try a restart. Keep personal details out of this prototype.")
        self.identify()
        self.show()

    def identify(self):
        self.root.title(f"Circuit desk    /    B1 · {self.name}    /    {self.version}")
        self.memory = DEFAULT/"sessions"/self.name/self.agent.id

    def menu(self):
        bar = tk.Menu(self.root,tearoff=False)
        day = tk.Menu(bar,tearoff=False)
        day.add_command(label="Save this live state",command=self.remember)
        day.add_command(label="Resume latest live state",command=self.restore)
        day.add_separator()
        day.add_command(label="Sleep and save a new version…",command=self.sleep)
        day.add_command(label="Open latest learned version…",command=self.reopen)
        day.add_command(label="Reopen original model…",command=lambda:self.reopen(True))
        day.add_separator()
        day.add_command(label="Close",command=self.close)
        bar.add_cascade(label="Day",menu=day)
        group = tk.Menu(bar,tearoff=False)
        for label,items in EXAMPLES.items():
            options = tk.Menu(group,tearoff=False)
            for line in items:
                options.add_command(label=line,command=lambda q=line:self.fill(q))
            group.add_cascade(label=label,menu=options)
        bar.add_cascade(label="Examples",menu=group)
        options = tk.Menu(bar,tearoff=False)
        options.add_checkbutton(label="Keep window on top",variable=self.keep,
                                command=lambda:self.root.attributes("-topmost",self.keep.get()))
        options.add_command(label="What gets saved?",command=self.info)
        bar.add_cascade(label="Window",menu=options)
        self.root.config(menu=bar)
        self.menus = bar

    def reset_text(self,line):
        self.chat.configure(state="normal")
        self.chat.delete("1.0","end")
        self.chat.configure(state="disabled")
        self.note("Desk",line)

    def info(self):
        messagebox.showinfo("Local memory",
          "Save state records the model’s current memory for these exact weights. "
          "Sleep uses accumulated activity to change its weights, saves a separate copy and starts a new day. "
          "Neither action records the chat text. Both kinds of file may contain private facts. "
          "They are stored unencrypted under the private preview folder. "
          "Closing the window does not save anything automatically.",parent=self.root)

    def restore(self):
        try:
            super().restore()
        except (pickle.UnpicklingError,AttributeError,TypeError):
            self.bar.config(text="Unable to read that model state. Live memory was kept.")

    def reset(self):
        self.agent.new()
        self.reset_surface("Live state cleared. The selected weights and saved files are unchanged.")

    def reset_surface(self,line):
        self.board = LocalBoard(self.agent,self.panel)
        self.value.set("")
        self.change("paper",first=True)
        self.identify()
        self.reset_text(line)

    def proceed(self,question):
        paused = self.paused
        self.paused = True
        try:
            return messagebox.askokcancel("Start a new day",question,parent=self.root)
        finally:
            self.paused = paused

    def sleep(self):
        if not self.agent.state.gram.any():
            self.bar.configure(text="No messages yet. Share a fact before trying sleep.")
            return
        if not self.proceed("Learn from this session, save a new private copy and clear the live state? "
                            "This may preserve sensitive facts or change earlier answers. "
                            "The original weights will be left intact."):
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        saved = self.folder/(stamp+".pt")
        try:
            self.agent.sleep_into(saved)
        except (ValueError,RuntimeError,OSError,AssertionError):
            self.bar.configure(text="No verified copy was saved. The current state and weights are unchanged.")
            return
        self.version = display_name(saved)
        self.reset_surface("New day. Only the updated weights carry information from yesterday. "
                           "Try asking about a fact before telling it again.")

    def reopen(self,original=False):
        try:
            path = self.original if original else latest(self.name)
        except FileNotFoundError:
            self.bar.configure(text="No learned copy for this model. Use Day → Sleep to make one.")
            return
        if not self.proceed("Open the "+("original" if original else "latest learned")+
                            " model? This clears the live session. Unsaved information will be lost."):
            return
        try:
            agent = open_for(self.name,path)
        except (RuntimeError,OSError,ValueError,AssertionError,KeyError,EOFError,pickle.UnpicklingError):
            self.bar.configure(text="Could not verify that version. The current session remains open.")
            return
        self.agent = agent
        self.version = "Original" if original else display_name(path)
        self.reset_surface("Reopened "+self.version+" with no live memory or transcript.")

    def change(self,mode,first=False):
        if not isinstance(self.board,LocalBoard):
            self.board = LocalBoard(self.agent,self.panel)
        if not first:
            self.board.clear("paper")
            self.board.advance()
        self.board.clear(mode)
        self.seen = 0
        for m,btn in self.buttons.items():
            btn.configure(bg=GREEN if mode==m else "#e7eeed",fg=WHITE if mode==m else INK)
        self.canvas.configure(cursor="crosshair" if mode=="guide" else "arrow")
        self.hint.configure(text=HINTS[mode],fg=SOFT)
        self.bar.configure(text="Actions stay in this window. Changing the display keeps the conversation.")
        self.show()

    def show(self):
        super().show()
        if self.board.mode=="buttons":
            b = self.board
            self.canvas.itemconfigure(self.cursor,outline="#ffa453",fill="#ffe4a3" if b.contact else "")
            if self.seen!=len(b.releases) or b.contact:
                last = "none" if not b.releases else (
                    "off target" if b.releases[-1] is None else COLOURS[b.releases[-1]])
                line = "Button held" if b.contact else "Last release on "+last
                self.hint.configure(text=f"{line}    ·    {b.presses} presses    ·    {len(b.releases)} releases",
                                    fg=GREEN if last not in ("none","off target") else ORANGE)
                self.seen = len(b.releases)
        else:
            self.canvas.itemconfigure(self.cursor,fill="")


def latest(name):
    assert name in NAMES
    path = DEFAULT/"versions"/name
    options = sorted(p for p in path.glob("*.pt") if re.fullmatch(r"[0-9]{8}T[0-9]{12}Z",p.stem)
                     and not p.is_symlink() and p.is_file())
    if not options:
        raise FileNotFoundError("No saved model")
    return options[-1]


def display_name(path):
    dt = datetime.strptime(path.stem,"%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("Learned %d %b %H:%M")


def open_for(name,path):
    checked = check_file(path)
    if (path.is_symlink() or name not in NAMES or
            (checked!=DEFAULT.resolve()/(name+".pt") and checked.parent!=DEFAULT.resolve()/"versions"/name)):
        raise ValueError("Choose a package in the preview folder.")
    agent = Desk.open(checked)
    if agent.name!=name:
        raise ValueError("Wrong model.")
    return agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",choices=NAMES,default="C1")
    ap.add_argument("--learned",action="store_true")
    ap.add_argument("--check-ui",action="store_true")
    opt = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    original = DEFAULT/(opt.model+".pt")
    try:
        path = latest(opt.model) if opt.learned else original
        agent = open_for(opt.model,path)
    except (OSError,ValueError,KeyError,RuntimeError,EOFError,pickle.UnpicklingError):
        ap.error("Unable to load that local model. See the preview section in README.md.")
    root = tk.Tk()
    root.withdraw()
    ui = CompanionWindow(root,agent,original,display_name(path) if opt.learned else "Original")
    if opt.check_ui:
        check_ui(ui)
        ui.close()
    else:
        root.deiconify()
        ui.update()
        root.mainloop()


def check_ui(ui):
    from lessons import words,Q
    assert all(0<len(words(q))<=Q for items in EXAMPLES.values() for q in items)
    smoke(ui)
    ui.change("buttons")
    assert ui.board.lit.shape==(1,128,128,3)
    for color,point in enumerate(ui.board.centres):
        ui.panel.press(point)
        assert ui.panel.release(point)==color
    ui.board.advance(4)
    ui.show()
    ui.root.update_idletasks()
    assert ui.root.winfo_reqwidth()<=1030
    assert ui.root.winfo_reqheight()<=726
    ui.change("paper")
    print(ui.name,"four surfaces, buttons, example lengths and layout checked")


if __name__=="__main__":
    main()
