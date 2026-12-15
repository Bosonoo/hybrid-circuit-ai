"""PWb. Inspect the same selected connection across four real steps."""
import argparse
from dataclasses import dataclass,field
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_desk import Listener,Tick,Scope,tk,ttk,WORK,NAMES,setup,contributions,INK
from pulse_world import make as original
from pulse_local import make as revised


FACTORIES = {"PW1":original,"PW1R":revised}


@dataclass
class View:
    source: int = -2     # -2 = overview, -1 = largest other input


@dataclass(frozen=True)
class WireTick(Tick):
    old: torch.Tensor | None
    new: torch.Tensor | None
    sent: torch.Tensor
    coeff: torch.Tensor
    sensor: torch.Tensor
    view: View = field(compare=False)

    def wire(self,j):
        i = self.view.source
        if i==-1:
            i = contributions(self.signals,j)[1]
        assert 0<=i<len(self.after)
        other = self.signals[j].clone()
        other[j] = other[i] = 0.
        return i,float(self.signals[j,i]),float(other.sum())

    def show(self,j):
        if self.view.source==-2:
            return super().show(j)
        i,here,rest = self.wire(j)
        if self.old is None:
            trace = "Fixed link, no stored history"
        else:
            trace = f"History   {self.old[j,i]:+.5f}  →  {self.new[j,i]:+.5f}"
        if i==j:
            note = "Selected the cell’s own signal."
        elif here==0:
            note = "No signal on this wire."
        elif rest==0:
            note = "Other paths balance out."
        elif here*rest>0:
            note = "Other paths reinforce this wire."
        elif abs(rest)>abs(here):
            note = "Other paths reverse its sign."
        elif abs(rest)==abs(here):
            note = "Other paths cancel this wire."
        else:
            note = "Other paths weaken this wire."
        return [f"From {i+1:02} to {j+1:02}     {self.before[j]:+.4f} → {self.after[j]:+.4f}",
                trace,
                f"Source output           {self.sent[i]:+.5f}",
                f"Signed coefficient      {self.coeff[j,i]:+.5f}",
                f"This wire               {here:+.5f}",
                f"Other outside inputs    {rest:+.5f}",note]


class WireListener(Listener):
    def __init__(self,n,folder=None,enable=False,tag="PW1"):
        super().__init__(n,folder,enable,tag,FACTORIES[tag])
        self.view = View()

    @torch.inference_mode()
    def respond(self,line):
        if self.net.family!="C":
            return super().respond(line)
        core = self.net.pulsecore
        records = []
        ordinary = core.step
        assert "step" not in core.__dict__

        def watch(state,x,p):
            v,m = state
            _,gain,_,fixed,variable = p
            before = m[0].clone() if core.remember else None
            result = ordinary(state,x,p)
            after = result[1][0].clone() if core.remember else None
            coeff = fixed+variable*before if core.remember else fixed.clone()
            records.append((before,after,(v[0]*gain).tanh(),coeff,x[0].clone(),self.view))
            return result

        core.step = watch
        try:
            reply = super().respond(line)
        finally:
            del core.step
        self.ticks = tuple(WireTick(t.before,t.after,t.inputs,t.signals,t.keep,*record)
                           for t,record in zip(self.ticks,records,strict=True))
        return reply


class WireScope(Scope):
    def __init__(self,r,app):
        super().__init__(r,app)
        r.title("Circuit Wires    /    "+app.tag+" · "+app.n)
        r.grid_slaves(row=0,column=0)[0].configure(text="Circuit Wires")
        self.sources = None
        if app.net.family!="C":
            self.log("Note","GRU comparison. The grid shows the hidden values and their changes.")
            return
        r.minsize(860,630)
        bar = tk.Frame(self.container,bg="white")
        bar.pack(before=self.view,fill="x",padx=10,pady=(1,6))
        tk.Label(bar,bg="white",fg=INK,text="Input",font=("Segoe UI",10)).pack(side="left",padx=(0,8))
        self.sources = ttk.Combobox(bar,state="readonly",width=16,font=("Segoe UI",10),
                   values=["All inputs","Largest outside"]+[f"From cell {i+1:02}" for i in range(app.net.nodes)])
        self.sources.current(0)
        self.sources.bind("<<ComboboxSelected>>",self.pick)
        self.sources.pack(side="left",fill="x",expand=True)
        self.log("Note","Click the receiving cell. Choose Largest outside to find its strongest input "
                 "at this step, or pick a number to follow one sender through all four steps. "
                 "History changes after the signal passes.")

    def pick(self,*_):
        self.app.view.source = self.sources.current()-2
        self.redraw()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name",default="C1",choices=NAMES)
    p.add_argument("--model",default="PW1",choices=FACTORIES)
    a = p.parse_args(argv)
    setup()
    if not (WORK/"preview"/a.model/(a.name+".pt")).is_file():
        p.error(a.model+" private package required. See PULSE_WORLD.md.")
    listener = WireListener(a.name,tag=a.model)
    root = tk.Tk()
    WireScope(root,listener)
    root.mainloop()


if __name__=="__main__":
    main()
