"""A private conversation with one network. Never touches the system pointer."""
import sys
from pathlib import Path
import argparse
import os
import tkinter as tk
from tkinter import ttk,messagebox
from tkinter.scrolledtext import ScrolledText
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_restart import make,load_live,save_live,setup,speak,WORK,NAMES,digest
from world_text import SAMPLE
from world_units import OTHER

PAPER = "#faf8f2"
INK = "#123641"
MUTED = "#476570"
ACCENT = "#116961"
ORANGE = "#ad4422"
DIRS = dict(zip("6842",[(1,0),(0,-1),(-1,0),(0,1)]))


class Session:
    def __init__(self,tag,n,folder=None,enable=True,factory=make):
        self.tag,self.n = tag,n
        folder = Path(folder or WORK/"preview"/tag)
        self.resume = folder/(n+"_live.pt")
        name,self.net,self.c,_ = load_live(folder/(n+".pt"),factory)
        assert name==n
        self.loaded = False
        self.disk = enable
        if enable and self.resume.exists():
            k,net,c,s = load_live(self.resume,factory)
            assert k==n and c.lex==self.c.lex and len(s.cells)==1
            assert digest(net.state_dict())==digest(self.net.state_dict())
            self.state = s
            self.loaded = True
        else:
            self.state = self.net.rest(1)

    def save(self):
        if self.disk:
            save_live(self.resume,self.n,self.net,self.c,self.state)

    def clear(self):
        self.state = self.net.rest(1)
        self.save()
        self.loaded = False

    def respond(self,line):
        ids = self.c.question(line,known=False)
        out,s = speak(self.net,self.c,torch.tensor([[ids]]),self.state)
        self.state = s
        self.save()
        return out[0],OTHER in ids


def points(text):
    if not text or not set(text)<=set(DIRS):
        return []
    path = [(0,0)]
    for t in text:
        dx,dy = DIRS[t]
        x,y = path[-1]
        path.append((x+dx,y+dy))
    return path


class Window:
    def __init__(self,root,app):
        self.r,self.app = root,app
        self.job = None
        self.path = []
        self.progress = 0
        root.title("Circuit Sketchbook")
        root.geometry("1000x680")
        root.minsize(810,525)
        root.configure(bg=PAPER,padx=24,pady=18)
        root.grid_columnconfigure(0,weight=55,uniform="desk")
        root.grid_columnconfigure(1,weight=45,uniform="desk")
        root.grid_rowconfigure(2,weight=1)
        def label(parent,s,size=10,weight="normal",color=INK):
            return tk.Label(parent,text=s,bg=PAPER,fg=color,font=("Segoe UI",size,weight),anchor="w")
        label(root,"Circuit Sketchbook",20,"bold").grid(row=0,column=0,sticky="w")
        top = tk.Frame(root,bg=PAPER)
        top.grid(row=0,column=1,sticky="e")
        label(top,app.tag+"   /   "+app.n,11,"bold",ACCENT).pack(side="left",padx=12)
        ttk.Button(top,text="Start fresh",command=self.fresh).pack(side="right")
        state = ("Resumed locally" if app.loaded else "Fresh state") if app.disk else "Temporary session"
        self.label = label(root,state+"   ·   One model   ·   Short English sentences only",10,color=MUTED)
        self.label.grid(row=1,column=0,columnspan=2,sticky="we",pady=(2,16))
        self.chat = ScrolledText(root,wrap="word",font=("Segoe UI",11),bg="white",fg=INK,
                                 relief="flat",padx=16,pady=12,cursor="arrow",state="disabled")
        self.chat.grid(row=2,column=0,sticky="nsew",padx=(0,14))
        for key,color in (("You",MUTED),("Circuit",ACCENT),("Note",ORANGE)):
            self.chat.tag_config(key,foreground=color,font=("Segoe UI",10,"bold"),spacing1=6)
        self.board = tk.Canvas(root,bg="#ffffff",highlightbackground="#dddcd6",highlightthickness=1)
        self.board.grid(row=2,column=1,sticky="nsew")
        self.board.bind("<Configure>",self.paint)
        self.code = label(root,"A line appears when the model answers in pen steps.",10,color=MUTED)
        self.code.grid(row=3,column=0,columnspan=2,sticky="we",pady=(9,0))
        self.tip = label(root,"Try a line from this list, or type your own. Capitals and punctuation matter.",10,color=MUTED)
        self.tip.grid(row=4,column=0,columnspan=2,sticky="we",pady=(9,3))
        self.examples = ttk.Combobox(root,state="readonly",values=SAMPLE,font=("Segoe UI",11))
        self.examples.grid(row=5,column=0,columnspan=2,sticky="we")
        self.examples.set("Choose a sentence to edit")
        self.examples.bind("<<ComboboxSelected>>",self.choose)
        bottom = tk.Frame(root,bg=PAPER)
        bottom.grid(row=6,column=0,columnspan=2,sticky="nsew",pady=(9,7))
        self.ask = tk.Entry(bottom,fg=INK,relief="solid",bd=1,font=("Segoe UI",12))
        self.ask.pack(side="left",fill="both",expand=True,ipady=7)
        self.ask.bind("<Return>",self.send)
        tk.Button(bottom,text="Send",command=self.send,bg=ACCENT,fg="white",relief="flat",
                  font=("Segoe UI",11,"bold"),padx=24).pack(side="right",padx=(9,0))
        label(root,("State saves after each reply. No transcript is saved. Use made-up facts."
              if app.disk else "Temporary. No conversation or state is saved."),
              9,color=MUTED).grid(row=7,column=0,columnspan=2,sticky="w")
        self.ask.focus_set()
        self.log("Note","Try ‘My dog's name is Rex.’ then ‘What is my dog's name?’"
                 "\nOr describe a picture, ask me to draw it, and change your mind.")

    def choose(self,*_):
        self.ask.delete(0,tk.END)
        self.ask.insert(0,self.examples.get())
        self.ask.focus_set()

    def log(self,who,line):
        self.chat.configure(state="normal")
        self.chat.insert(tk.END,who+"\n",who)
        self.chat.insert(tk.END,line+"\n\n")
        self.chat.configure(state="disabled")
        self.chat.see(tk.END)

    def cancel(self):
        if self.job is not None:
            self.r.after_cancel(self.job)
            self.job = None

    def fresh(self):
        if not messagebox.askyesno("Start fresh","Clear this model’s current conversation state?"):
            return
        self.app.clear()
        self.chat.configure(state="normal")
        self.chat.delete("1.0",tk.END)
        self.chat.configure(state="disabled")
        self.cancel()
        self.path = []
        self.paint()
        self.code.config(text="Ready for a new drawing")
        self.label.config(text="Fresh state   ·   One model   ·   Short English sentences only")
        self.ask.focus_set()

    def send(self,*_):
        q = self.ask.get().strip()
        if not q:
            return
        try:
            reply,outside = self.app.respond(q)
        except ValueError:
            self.log("Note","Too long. Try one sentence of at most 24 words, spaces and marks combined.")
            return
        except OSError as e:
            messagebox.showerror("Could not save the latest state",str(e))
            return
        self.ask.delete(0,tk.END)
        self.log("You",q)
        ended = reply.endswith("\n")
        text = reply.removesuffix("\n")
        self.log("Circuit",text or "(empty reply)")
        if outside:
            self.log("Note","At least one word is outside the vocabulary. It went in as an unknown symbol.")
        if not ended:
            self.log("Note","The model did not finish the line within 25 steps.")
        route = points(text)
        if route:
            self.cancel()
            self.path = route
            self.progress = 0
            self.code.config(text=f"Last drawing   ·   {len(text)} steps   ·   {text}")
            self.animate()
        self.ask.focus_set()

    def animate(self):
        self.job = None
        self.progress += 1
        self.paint()
        if self.progress<len(self.path)-1:
            self.job = self.r.after(75,self.animate)

    def paint(self,*_):
        c = self.board
        c.delete("all")
        w,h = c.winfo_width(),c.winfo_height()
        if min(w,h)<40:
            return
        path = self.path or [(0,0)]
        x,y = list(zip(*path))
        unit = min(25,(w-42)/max(1,max(x)-min(x)),(h-42)/max(1,max(y)-min(y)))
        ox,oy = (w-unit*(max(x)+min(x)))/2,(h-unit*(max(y)+min(y)))/2
        for i in range(int(-ox/unit)-1,int((w-ox)/unit)+1):
            for j in range(int(-oy/unit)-1,int((h-oy)/unit)+1):
                a,b = ox+i*unit,oy+j*unit
                c.create_oval(a-1,b-1,a+1,b+1,fill="#d6e1dd",outline="")
        live = [(ox+a*unit,oy+b*unit) for a,b in path[:self.progress+1]]
        if len(live)>1:
            c.create_line(*live,fill=ACCENT,width=4,capstyle="round",joinstyle="round")
        if self.path:
            c.create_oval(ox-6,oy-6,ox+6,oy+6,outline=INK,width=2)
            a,b = live[-1]
            c.create_oval(a-4,b-4,a+4,b+4,fill=ORANGE,outline="white")
        else:
            c.create_text(w/2,h/2,text="Pen ready",fill=MUTED,font=("Segoe UI",14))


def check(tag,n,factory):
    import tempfile
    from world_text import Codec
    from world_restart import state_hash
    # Use a fresh folder and artificial weights. Never read or write a live visit.
    with tempfile.TemporaryDirectory(dir=WORK) as stage:
        folder = Path(stage)
        model = factory(n).eval()
        c = Codec()
        save_live(folder/(n+".pt"),n,model,c,model.rest(2))
        app = Session(tag,n,folder,factory=factory)
        q,unknown = app.respond(SAMPLE[1])
        assert not unknown
        h = state_hash(app.state)
        test = Session(tag,n,folder,factory=factory)
        assert test.loaded and state_hash(test.state)==h
        assert app.respond(SAMPLE[4])==test.respond(SAMPLE[4])
        assert test.respond("Blorpkins.")[1]
        assert points("6842")[-1]==(0,0) and not points("684x2")
        test.clear()
        assert state_hash(test.state)==state_hash(model.rest(1))
        r = tk.Tk()
        r.withdraw()
        ui = Window(r,test)
        ui.ask.insert(0,SAMPLE[0])
        ui.send()
        assert not ui.ask.get()
        ui.board.configure(width=332,height=210)
        r.update_idletasks()
        ui.board.winfo_width = lambda:332
        ui.board.winfo_height = lambda:210
        ui.path = points("222444888")
        ui.progress = len(ui.path)-1
        ui.paint()
        assert any(ui.board.type(q)=="line" for q in ui.board.find_all())
        r.destroy()
    print(tag,n,"private restart, alphabet, pen and window checks passed")


def main(tag="DW1",factory=make):
    p = argparse.ArgumentParser()
    p.add_argument("--name",default="C1",choices=NAMES)
    p.add_argument("--temporary",action="store_true")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    setup()
    if a.check:
        return check(tag,a.name,factory)
    if not (WORK/"preview"/tag/(a.name+".pt")).exists():
        p.error("Private package needed. See MIXED_WORLD.md.")
    app = Session(tag,a.name,enable=not a.temporary,factory=factory)
    r = tk.Tk()
    Window(r,app)
    r.mainloop()


if __name__=="__main__":
    main()
