"""PWa. Display-only measurements of a single PW1 user's last four steps."""
from pathlib import Path
from dataclasses import dataclass
import argparse
import math
import sys
import tkinter as tk
from tkinter import ttk
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_desk import Session,Window,PAPER,INK,ACCENT,MUTED
from pulse_world import TAG,make,NAMES,setup
from world_restart import WORK

BLUE = "#087769"
RUST = "#bd512f"


def contributions(a,j):
    x = a[j].clone()
    own = float(x[j])
    x[j] = 0.
    idx = int(x.abs().argmax())
    if idx==j:
        idx = (idx+1)%len(x)
    largest = float(x[idx])
    x[idx] = 0.
    return own,idx,largest,float(x.sum())


@dataclass(frozen=True)
class Tick:
    before: torch.Tensor
    after: torch.Tensor
    inputs: torch.Tensor | None
    signals: torch.Tensor | None
    keep: torch.Tensor | None

    def reconstruct(self):
        return self.keep*self.before+(1.-self.keep)*(self.inputs+self.signals.sum(1))

    def show(self,j):
        head = f"Cell {j+1:02}     {self.before[j]:+.4f}  →  {self.after[j]:+.4f}"
        if self.inputs is None:
            return [head,"GRU hidden value",f"Change     {self.after[j]-self.before[j]:+.4f}",
                    "No circuit current breakdown."]
        own,i,top,rest = contributions(self.signals,j)
        out = [head,f"Sensor  {self.inputs[j]:+.4f}      Self  {own:+.4f}",
               f"Largest from {i+1:02}         {top:+.4f}",f"Other outside inputs    {rest:+.4f}",
               f"Outside sum             {top+rest:+.4f}"]
        if top*(top+rest)<0:
            note = "Other paths reverse the largest."
        elif abs(top+rest)<abs(top):
            note = "Other paths weaken the largest."
        elif abs(top+rest)>abs(top):
            note = "Other paths add to the largest."
        else:
            note = "Other paths balance out."
        out.extend([f"Kept {self.keep[j]:.1%} of the previous value.",note])
        return out


class Listener(Session):
    def __init__(self,n,folder=None,enable=True,tag=TAG,factory=make):
        super().__init__(tag,n,folder,enable,factory)
        self.ticks = ()

    def clear(self):
        self.ticks = ()
        super().clear()

    def respond(self,line):
        # Read-only hook on the real step, restored even on invalid input.
        records = []
        ordinary = self.net.step
        circuit = self.net.family=="C"
        assert "step" not in self.net.__dict__
        def watch(v,m,x,p):
            result = ordinary(v,m,x,p)
            sensor = signals = keep = None
            if circuit:
                keep,gain,div,fixed,variable = p
                gain_out = (v[0]*gain).tanh()
                coeff = fixed+variable*m[0] if self.net.live else fixed
                signals = (coeff*gain_out[None,:]).clone()
                sensor = (x[0]*div).clone()
                keep = keep.clone()
            records.append(Tick(v[0].clone(),result[0][0].clone(),sensor,signals,keep))
            return result
        self.net.step = watch
        try:
            pair = super().respond(line)
        finally:
            del self.net.step
        assert len(records)==4
        self.ticks = tuple(records)
        return pair


def tint(x):
    # Stable signed scale. Square root keeps small values visible.
    target = (2,114,103) if x>=0 else (188,67,28)
    r = math.sqrt(min(abs(x),1.))
    color = (round(240*(1.-r)+v*r) for v in target)
    return "#%02x%02x%02x"%tuple(color)


class Scope(Window):
    def __init__(self,r,app):
        super().__init__(r,app)
        r.title("Circuit Pulse    /    "+app.tag+" · "+app.n)
        title = r.grid_slaves(row=0,column=0)[0]
        title.configure(text="Circuit Pulse")
        top = r.grid_slaves(row=0,column=1)[0]
        self.opened = tk.BooleanVar(r,True)
        ttk.Checkbutton(top,text="Show pulse",variable=self.opened,command=self.toggle).pack(side="right",padx=4)
        self.i,self.cell,self.box = 3,0,None
        self.container = tk.Frame(r,bg="white",highlightthickness=1,highlightbackground="#d2dbd8")
        self.container.grid(row=2,column=1,sticky="nsew")
        self.tabs = tk.Frame(self.container,bg="white")
        self.tabs.pack(fill="x",pady=6,padx=7)
        self.buttons = []
        for j,word in enumerate(("Pulse","+1","+2","+3")):
            bt = tk.Button(self.tabs,text=word,font=("Segoe UI",10,"bold"),relief="flat",bd=0,
                           pady=4,command=lambda k=j:self.tick(k))
            bt.pack(side="left",expand=True,fill="x",padx=2)
            self.buttons.append(bt)
        self.view = tk.Canvas(self.container,bg="white",highlightthickness=0,width=266,height=222)
        self.view.pack(expand=True,fill="both")
        self.view.bind("<Configure>",self.redraw)
        self.view.bind("<Button-1>",self.select_cell)
        self.container.lift()
        self.log("Note","The same network runs once per line. Click a cell to see what reached it. "
                 "Turn off Show pulse to see the paper.")
        self.tick(0)

    def toggle(self):
        if self.opened.get():
            self.container.grid()
            self.container.lift()
            self.redraw()
        else:
            self.container.grid_remove()
            self.paint()

    def tick(self,i):
        self.i = i
        for j,b in enumerate(self.buttons):
            b.configure(bg=ACCENT if j==i else "#edf3f1",fg="white" if j==i else INK)
        self.redraw()

    def select_cell(self,event):
        if self.box is None:
            return
        x,y,dx,dy,n = self.box
        a = int((event.x-x)//dx)
        b = int((event.y-y)//dy)
        if 0<=a<10 and b>=0 and b*10+a<n:
            self.cell = b*10+a
            self.redraw()

    def fresh(self):
        super().fresh()
        self.redraw()

    def send(self,*args):
        super().send(*args)
        if self.app.ticks:
            self.tick(0)

    def render(self,w,h):
        a = self.view
        a.delete("all")
        self.box = None
        def text(x,y,t,c=INK,size=10,mono=False,center=False):
            return a.create_text(x,y,text=t,fill=c,anchor="center" if center else "w",
                                 font=("Consolas" if mono else "Segoe UI",-size))
        if not self.app.ticks:
            text(w/2,h/2-15,"Send a line to see its pulse.",INK,16,center=True)
            text(w/2,h/2+13,"The next three steps have no new input.",MUTED,12,center=True)
            return
        t = self.app.ticks[self.i]
        count = len(t.after)
        rows = (count+9)//10
        x = 13
        dx = (w-2*x)/10
        sep = max(14,min(21,round(h*.052)))
        dh = max(7,min(28,(h-46-7*sep)/rows))
        top = 27
        self.box = (x,top,dx,dh,count)
        text(x,11,"−1  negative",RUST,12)
        text(w*.41,11,"0  neutral",MUTED,12)
        text(w-95,11,"+1  positive",BLUE,12)
        for j,z in enumerate(t.after.tolist()):
            left = x+(j%10)*dx
            y = top+(j//10)*dh
            active = j==self.cell
            a.create_rectangle(left+1,y+1,left+dx-1,y+dh-1,fill=tint(z),
                               outline=INK if active else "white",width=2 if active else 1)
            if dh>=15:
                text(left+dx/2,y+dh/2,str(j+1),"white" if abs(z)>.39 else INK,11,True,True)
        info = t.show(self.cell)
        y = top+rows*dh+16
        for j,line in enumerate(info):
            last = j==len(info)-1
            text(x+2,y+j*sep,line,ACCENT if last else INK,min(15,sep-1),mono=not last)

    def redraw(self,*_):
        self.render(max(268,self.view.winfo_width()),max(224,self.view.winfo_height()))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name",default="C1",choices=NAMES)
    parser.add_argument("--temporary",action="store_true")
    a = parser.parse_args(argv)
    setup()
    if not (WORK/"preview"/TAG/(a.name+".pt")).is_file():
        parser.error("PW1 private package required. See PULSE_WORLD.md.")
    listener = Listener(a.name,enable=not a.temporary)
    r = tk.Tk()
    Scope(r,listener)
    r.mainloop()


if __name__=="__main__":
    main()
