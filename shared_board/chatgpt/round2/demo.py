"""Run the circuit offline in a small local window. No access to the real pointer."""
import argparse
import datetime
from pathlib import Path
import sys
import time
import tkinter as tk
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_model import Device,FOLDER,WORK,words
from board_view import Board
from train import setup

INK,SOFT,LINE = "#19354a","#566c77","#d3dfdf"
GREEN,LIGHT,MINT = "#006f62","#f2f6f5","#dbf0ea"
WHITE,ORANGE = "#ffffff","#c45319"
ZOOM = 3
SIDE = 128*ZOOM


def face(size=15,strong=False):
    return ("Segoe UI",-size,"bold" if strong else "normal")


def label(master,text,fg=INK,size=15,bold=False,**kw):
    return tk.Label(master,text=text,fg=fg,font=face(size,bold),bg=master["bg"],anchor="w",**kw)


def button(master,text,command,primary=False):
    bg,fg = (GREEN,WHITE) if primary else ("#e7eeed",INK)
    return tk.Button(master,text=text,command=command,bg=bg,fg=fg,activebackground=MINT,
                     activeforeground=INK,padx=11,pady=5,font=face(14,True),cursor="hand2",
                     relief="flat",borderwidth=0,highlightthickness=0,takefocus=True)


class Window:
    def __init__(self,root,device,name,trial):
        self.root,self.agent,self.name = root,device,name
        self.board = Board(device)
        self.paused = False
        self.quick = True
        self.after_id = None
        self.memory = WORK/"preview"/"memory"/device.id
        self.saving = False
        root.title("Circuit desk")
        root.geometry("1030x726")
        root.minsize(960,695)
        root.configure(bg=LIGHT)
        root.protocol("WM_DELETE_WINDOW",self.close)
        strip = tk.Frame(root,bg=INK,padx=24,pady=9)
        strip.pack(fill="x")
        label(strip,"Circuit desk",WHITE,22,True).pack(side="left")
        label(strip,f"   /   {trial}  ·  {name}  ·  {'Circuit' if name.startswith('C') else 'GRU'}",
              "#cfe3ec",14).pack(side="left")
        label(strip,"LOCAL  /  SIMULATED HAND","#9be3d4",12,True).pack(side="right")
        content = tk.Frame(root,bg=LIGHT,padx=21,pady=9)
        content.pack(fill="both",expand=True)
        content.rowconfigure(0,weight=1)
        content.columnconfigure(0,weight=1)
        def block(col,pad):
            f = tk.Frame(content,bg=WHITE,padx=18,pady=10,
                         highlightbackground=LINE,highlightthickness=1)
            f.grid(row=0,column=col,sticky="nsew",padx=pad)
            return f
        left,right = block(0,(0,12)),block(1,0)
        label(left,"Conversation",size=21,bold=True).pack(fill="x")
        label(left,"Short messages work best. Replies can be wrong.",SOFT,14).pack(fill="x",pady=(2,10))
        # Only a display. Text in this widget never goes to the network.
        history = tk.Frame(left,bg=WHITE)
        history.pack(fill="both",expand=True)
        scroll = tk.Scrollbar(history)
        scroll.pack(side="right",fill="y")
        self.chat = tk.Text(history,font=face(16),height=3,width=12,bg="#fafbfb",fg=INK,
                            borderwidth=0,highlightthickness=0,wrap="word",padx=13,pady=10,
                            spacing3=3,yscrollcommand=scroll.set,state="disabled")
        self.chat.pack(side="left",fill="both",expand=True)
        scroll.configure(command=self.chat.yview)
        for k,colour in (("You",SOFT),("Model",GREEN),("Desk",ORANGE)):
            self.chat.tag_config(k,font=face(13,True),foreground=colour,spacing1=8)
        self.note("Desk","Type a message below. To try a drawing, choose Paper, then use the Picture example. "
                  "Wait for the pen to finish before sending another message.")
        examples = tk.Frame(left,bg=WHITE)
        examples.pack(fill="x",pady=(12,6))
        for title,q in (("Tell","My dog is called Kova."),("Recall","What is my dog called?"),
                        ("Picture","Draw a house, a tree and a sun."),("Point","Go to the blue spot.")):
            button(examples,title,lambda v=q:self.fill(v)).pack(side="left",padx=(0,5))
        row = tk.Frame(left,bg=WHITE)
        row.pack(fill="x",pady=(4,1))
        self.value = tk.StringVar()
        self.value.trace_add("write",self.counter)
        self.field = tk.Entry(row,textvariable=self.value,font=face(16),fg=INK,insertbackground=GREEN,
                              highlightthickness=1,highlightcolor=GREEN,highlightbackground="#afc7c5",
                              bg=WHITE,relief="flat",borderwidth=6)
        self.field.pack(side="left",fill="x",expand=True,ipady=2)
        self.field.bind("<Return>",self.send)
        button(row,"Send",self.send,True).pack(side="right",padx=(8,0))
        self.count = label(left,"0 / 16 words and punctuation marks",SOFT,13)
        self.count.pack(fill="x",pady=(3,10))
        controls = tk.Frame(left,bg=WHITE)
        controls.pack(fill="x")
        button(controls,"Save state",self.remember).pack(side="left",padx=(0,5))
        button(controls,"Load latest",self.restore).pack(side="left",padx=(0,5))
        button(controls,"Start fresh",self.reset).pack(side="left")
        label(left,"State stays on this computer. Save only when you choose.",SOFT,13).pack(fill="x",pady=(6,0))
        top = tk.Frame(right,bg=WHITE)
        top.pack(fill="x")
        label(top,"Hand",size=21,bold=True).pack(side="left")
        label(top,"128 × 128",SOFT,14).pack(side="right")
        modes = tk.Frame(right,bg=WHITE)
        modes.pack(fill="x",pady=(9,8))
        self.buttons = {}
        for mode,text in (("paper","Paper"),("spots","Targets"),("guide","Guide")):
            self.buttons[mode] = button(modes,text,lambda x=mode:self.change(x))
            self.buttons[mode].pack(side="left",padx=(0,5))
        button(modes,"Clear",lambda:self.change(self.board.mode)).pack(side="right")
        self.canvas = tk.Canvas(right,width=SIDE,height=SIDE,bg="#fdfbf4",highlightthickness=1,
                                highlightbackground=LINE,bd=0)
        self.canvas.pack(pady=(1,6))
        self.paper = self.canvas.create_image(1,1,anchor="nw")
        self.cursor = self.canvas.create_oval(0,0,1,1,outline=ORANGE,width=2)
        self.canvas.bind("<ButtonPress-1>",self.down)
        self.canvas.bind("<B1-Motion>",self.drag)
        self.canvas.bind("<ButtonRelease-1>",self.up)
        self.hint = label(right,"",SOFT,14,wraplength=SIDE,justify="left",height=2)
        self.hint.pack(fill="x",pady=(0,7))
        bottom = tk.Frame(right,bg=WHITE)
        bottom.pack(fill="x")
        self.pause = button(bottom,"Pause",self.halt)
        self.pause.pack(side="left",padx=(0,6))
        self.fast = button(bottom,"Speed  5×",self.speed)
        self.fast.pack(side="left")
        self.hand = label(bottom,"",GREEN,14,True)
        self.hand.pack(side="right")
        self.bar = label(root,"",SOFT,14)
        self.bar.pack(fill="x",padx=26,pady=(0,7))
        self.change("paper",first=True)
        self.field.focus_set()

    def counter(self,*_):
        n = len(words(self.value.get()))
        self.count.config(text=f"{n} / 16 words and punctuation marks",fg=ORANGE if n>16 else SOFT)

    def note(self,who,text):
        self.chat.config(state="normal")
        self.chat.insert("end",who+"\n",who)
        self.chat.insert("end",text+"\n")
        self.chat.see("end")
        self.chat.config(state="disabled")

    def fill(self,q):
        self.value.set(q)
        self.field.focus_set()
        self.field.icursor("end")

    def send(self,event=None):
        text = self.value.get().strip()
        if not text or self.board.pending:
            return
        try:
            reply,finished = self.board.hear(text)
        except ValueError as e:
            self.bar.config(text=str(e))
            return
        self.value.set("")
        self.note("You",text)
        self.note("Model",reply or "(No words generated.)")
        self.bar.config(text="Reply ended." if finished else "Reply reached the 24-token limit.")
        self.field.focus_set()

    def change(self,mode,first=False):
        if not first:
            self.board.clear("paper")
            # One empty frame between displays. No internal reset.
            self.board.advance()
        self.board.clear(mode)
        for m,btn in self.buttons.items():
            btn.config(bg=GREEN if m==mode else "#e7eeed",fg=WHITE if m==mode else INK)
        self.canvas.config(cursor="crosshair" if mode=="guide" else "arrow")
        self.hint.config(text=dict(paper="The ring is the hand. A new message can interrupt a drawing.",
            spots="Three coloured spots. Use the Point example to request one.",
            guide="Drag one simple line, then release. A dark mark shows the start.")[mode])
        self.bar.config(text="Only this window receives the model’s actions. Changing the canvas keeps the conversation.")
        self.show()

    def down(self,e):
        if self.board.mode!="guide":
            return
        self.change("guide")
        self.board.pending = True
        self.drag(e)

    def drag(self,e):
        if self.board.pending:
            self.board.add_point((e.x-1)/ZOOM,(e.y-1)/ZOOM)
            self.show()

    def up(self,e):
        if self.board.pending:
            self.drag(e)
            self.board.pending = False
            self.board.path.clear()

    def halt(self):
        self.paused = not self.paused
        self.pause.config(text="Resume" if self.paused else "Pause")

    def speed(self):
        self.quick = not self.quick
        self.fast.config(text="Speed  5×" if self.quick else "Speed  1×")

    def remember(self):
        now = datetime.datetime.now()
        try:
            self.memory.mkdir(parents=True,exist_ok=True)
            file = self.memory/(now.strftime("%Y%m%d-%H%M%S-%f")+".pt")
            data = self.agent.snapshot()
            with file.open("xb") as f:
                f.write(data)
            self.bar.config(text="Saved private model state at "+now.strftime("%H:%M:%S")+
                            ". It can contain facts you shared. The chat text and canvas are not saved.")
        except OSError:
            self.bar.config(text="Could not save the state in the local preview folder.")

    def restore(self):
        items = sorted(self.memory.glob("*.pt"))
        if not items:
            self.bar.config(text="No state saved for this model yet.")
            return
        try:
            self.agent.restore(items[-1].read_bytes())
        except (ValueError,OSError,RuntimeError,KeyError,EOFError):
            self.bar.config(text="That state could not be read. Your current session is unchanged.")
            return
        self.note("Desk","Restored the latest saved state. The canvas is unchanged.")

    def reset(self):
        self.agent.new()
        self.board = Board(self.agent)
        self.value.set("")
        self.chat.config(state="normal")
        self.chat.delete("1.0","end")
        self.chat.config(state="disabled")
        self.change("paper",first=True)
        self.note("Desk","Fresh state. Saved memories are still available.")

    def show(self):
        img = tk.PhotoImage(data=self.board.pixels(),format="PPM")
        self.bitmap = img.zoom(ZOOM,ZOOM)
        self.canvas.itemconfigure(self.paper,image=self.bitmap)
        x,y = [1+ZOOM*(v+.5) for v in self.board.pos[0].tolist()]
        self.canvas.coords(self.cursor,x-6,y-6,x+6,y+6)
        self.canvas.itemconfigure(self.cursor,outline="#ff9b4d" if self.board.mode=="spots" else ORANGE)
        self.hand.config(text=("Pen down" if self.board.contact else "Pen up")+
                         "   ·   "+", ".join(str(round(v)) for v in self.board.pos[0].tolist()))

    def update(self):
        t = time.perf_counter()
        if not self.paused and not self.board.pending:
            self.board.advance(5 if self.quick else 1)
            self.show()
        delay = max(2,20-round((time.perf_counter()-t)*1000))
        self.after_id = self.root.after(delay,self.update)

    def close(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.root.destroy()


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",default="C1",choices=("C1","C2","C3","G1","G2","G3"))
    ap.add_argument("--prefix",default="I1R")
    ap.add_argument("--check-ui",action="store_true")
    args = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    file = FOLDER/args.prefix/(args.model+".pt")
    if not file.is_file():
        ap.error("This model is not packaged locally. See the preview section in README.md.")
    agent = Device.open(file)
    root = tk.Tk()
    root.withdraw()
    ui = Window(root,agent,args.model,args.prefix)
    if args.check_ui:
        smoke(ui)
        ui.close()
    else:
        root.deiconify()
        ui.update()
        root.mainloop()


def smoke(ui):
    from types import SimpleNamespace
    root = ui.root
    root.update_idletasks()
    assert root.winfo_reqwidth()<=1030 and root.winfo_reqheight()<=726
    ui.fill("Hello.")
    ui.send()
    ui.change("spots")
    ui.board.advance()
    ui.change("guide")
    ui.down(SimpleNamespace(x=11,y=130))
    ui.drag(SimpleNamespace(x=91,y=200))
    ui.up(SimpleNamespace(x=162,y=221))
    ui.board.advance(2)
    ui.show()
    ui.halt()
    ui.speed()
    ui.reset()
    ui.update()
    root.update_idletasks()
    print(ui.name,"hidden window exercised",root.winfo_reqwidth(),root.winfo_reqheight())


if __name__=="__main__":
    run()
