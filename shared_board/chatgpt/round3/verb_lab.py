"""Verb Lab. Demonstrate a consequence, change tools, then draw a remembered badge."""
import argparse
from pathlib import Path
import re
import sys
import tkinter as tk
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from design_lab import DesignLab
from current_lab import (row,sheet,label,DEEP,PANEL,MID,MINT,AQUA,GOLD,WHITE,HUSH,ROSE,
                         UI,INK,OCC,TAGS,standard)
from studio_scene import motions
from consent_cell import Companion
from stamp_cell import screen,WAIT,PREVIEW,COMMIT,WATCH,LESSON,CHARGE
from mep_world import plates

FEEDBACK={WAIT:"Held back",PREVIEW:"Preview",COMMIT:"Keep",WATCH:"Watched"}
DEFAULT="mep"


def observe(net,q,sensor):
    before=net.state[CHARGE].clone()
    words,caps,drive,_,s=net.show([q],sensor.to(net.dev))
    trace=motions(s.start[0].tolist(),s.actions[0].tolist())
    assert list(trace[-1][:2])==s.finish[0].tolist()
    return dict(answer=words[0],cap=caps[0],input=drive[0],active=bool(s.active[0]),
                marks=int((net.state[INK][0,:,OCC]>.5).sum()),writing=bool(s.update[0]),
                drawing=bool(s.drawing[0]),pointing=bool(s.target[0]>=0),passive=bool(s.passive[0]),
                trace=trace,event=int(s.command[0]),changed=not torch.equal(net.state[CHARGE],before))


def tile(panel,z,tint=MINT):
    panel.delete("all")
    for i,t in enumerate(z):
        x,y=i%8*5+1,i//8*5+1
        if t:
            panel.create_rectangle(x,y,x+4,y+4,fill=tint,outline="")


def tools(seed):
    a,b=plates(True)
    r=np.random.default_rng(23717+seed)
    ix=r.integers(16,size=2)+[0,16]
    return torch.from_numpy(b[ix]).float(),torch.from_numpy(a[r.permutation(len(a))]).float()


def presentation(icons,objects,which,j,settle):
    # Five visible crops. Only the four physical before/after patterns
    # and tool badge enter the circuit. A click label is never an input.
    k=2*j%len(objects)
    old,new=objects[k],objects[k+1]
    down=old if settle is None else new
    released=new if settle else old
    return torch.stack((icons[which],old,new,down,released))[None]


class VerbLab(DesignLab):
    title="Verb Lab"
    prompts=("Please mep my badge.","What is my badge?","Point to my badge.","Draw my badge.")
    example_messages=(
        "This is a dax.","This is a wug.","My badge uses wug.","Your badge uses wug.",
        "My card uses wug.","Please mep this.","Please nep this.","Do not mep my badge.",
        "What is my badge?","Please mep my badge.","What is my badge?",
        "Please mep this.","Please nep this.","Please mep your badge.","What is your badge?",
        "Please mep my card.","What is my card?","What is your badge?","Call this daxil instead.",
        "What is my badge?","Point to my badge.","Draw my badge.")
    travel=len(example_messages)-2

    def __init__(self,*args,**kw):
        self.tool=0
        self.turn=0
        super().__init__(*args,**kw)
        self.root.minsize(1010,720)
        head=self.buttons["demo"].master
        bar=row(self.root,DEEP)
        bar.pack(after=head,fill="x",pady=(10,0),padx=14)
        self.badge=[]
        for i,name in enumerate(("A","B")):
            view=sheet(bar,width=42,height=42,bg=PANEL,cursor="hand2")
            view.pack(side="left",padx=(0,4))
            view.bind("<Button-1>",lambda e,j=i:self.choose(j))
            self.badge.append(view)
            self.btn(bar,"tool"+name,"Tool "+name,lambda j=i:self.choose(j)).pack(
                 side="left",padx=(0,13))
        label(bar,"New word",HUSH,13).pack(side="left",padx=(2,7))
        self.word=tk.StringVar(value=DEFAULT)
        self.field=tk.Entry(bar,textvariable=self.word,font=(UI,-15,"bold"),fg=DEEP,
                            bg=WHITE,insertbackground=DEEP,width=9,relief="flat")
        self.field.pack(side="left",padx=(0,8),ipady=5)
        for key,caption,keep in (("preview","Show preview",False),("commit","Show keep",True)):
            self.btn(bar,key,caption,lambda v=keep:self.demonstrate(v)).pack(side="left",padx=3)
        self.samples=[]
        for k,title in enumerate(("Start","Held","End")):
            t=row(bar,DEEP)
            t.pack(side="left",padx=(15 if not k else 4,0))
            view=sheet(t,width=42,height=42,bg=PANEL)
            view.pack()
            label(t,title,HUSH,11).pack()
            self.samples.append(view)
        self.flag=tk.StringVar()
        self.flagline=label(bar,"",GOLD,13,True,textvariable=self.flag,justify="right")
        self.flagline.pack(side="right",padx=5)
        self.clear_tools()
        self.note.set("Simulation only. Try Run example. A question or an imagined change can still trigger a real edit here.")
        self.render()

    def clear_tools(self):
        self.turn=0
        self.icons,self.objects=tools(self.seed)
        self.word.set(DEFAULT)
        self.choose(0)
        self.flag.set("Simulation only")
        for w in self.samples:
            w.delete("all")

    def choose(self,i,planned=False):
        if self.future or self.closed:
            return
        if not planned:
            self.demo=False
            self.stop()
        self.tool=i
        for j,name in enumerate(("A","B")):
            tile(self.badge[j],self.icons[j],MINT if i==j else HUSH)
            self.buttons["tool"+name].configure(bg=MINT if i==j else MID,fg=DEEP if i==j else WHITE)
        self.note.set("Active tool "+"AB"[i]+". Show a word or pick a named image to propose a change.")
        for view in self.samples:
            view.delete("all")

    def demonstrate(self,keep,planned=False):
        if self.closed or self.future:
            return
        word=self.word.get().strip().lower()
        if not re.fullmatch("[a-z]{1,10}",word):
            self.note.set("Give the tool one word with 1 to 10 letters, such as mep.")
            return
        self.world.focus=None
        self.insert("Please "+word+" this.")
        self.send(planned,keep)

    def send(self,planned=False,teach=None):
        if self.future or self.closed:
            return
        try:
            q=standard(self.entry.get().strip())
        except ValueError as exc:
            self.note.set(str(exc))
            return
        self.stop()
        if not planned:
            self.demo=False
        film=presentation(self.icons,self.objects,self.tool,self.turn,teach)
        self.turn+=1
        if teach is not None:
            for w,pix,tint in zip(self.samples,film[0,[1,3,4]],(HUSH,MINT,GOLD),strict=True):
                tile(w,pix,tint)
        picture=screen(self.world.photo(),film)
        self.write("You   ·   "+"AB"[self.tool]+"    "+q,"self")
        self.insert("")
        self.responded=None
        self.sources=None
        self.dirty=True
        self.read.set("Listening")
        self.note.set("The same circuit reads the message and the visible tool.")
        self.future=self.work.submit(observe,self.net,q,picture)
        self.root.after(12,self.check)

    def check(self):
        job=self.future
        super().check()
        if not job or self.future or not self.responded or self.closed:
            return
        q=self.responded
        if q["event"] in FEEDBACK:
            effect=FEEDBACK[q["event"]]
            text="Choice changed" if q["changed"] else "Choice untouched"
            self.flag.set(effect+"\n"+text)
            self.write(effect+"   ·   "+text.lower(),"reply")
            self.note.set("Pick a named picture to propose a change. Send “What is my badge?” to check what stayed.")
        elif q["changed"]:
            self.flag.set("Choice changed")

    def example_turn(self):
        if not self.demo:
            return
        t=self.stage
        if t in (5,11,15):
            self.choose(int(t==11),True)
        if t in (5,6,11,12):
            self.word.set("mep" if t in (5,11) else "nep")
            self.demonstrate(t in (5,12),True)
            return
        self.word.set(DEFAULT)
        k={0:0,1:1,7:0,9:0,13:0,15:0,18:0}.get(t)
        self.world.focus=None if k is None else self.world.slot[k]
        self.world.black=t==self.travel+1
        self.buttons["black"].configure(text="Show" if self.world.black else "Hide")
        self.render()
        self.insert(self.example_messages[t])
        self.send(True)

    def render(self):
        super().render()
        if hasattr(self,"field") and not self.closed and not self.future:
            lessons=int(self.net.state[LESSON][0,:,-1].gt(.5).sum())
            self.selection.set(self.selection.get().split("   ·   ")[0]+f"   ·   {lessons} lessons")

    def reset(self):
        if not super().reset():
            return False
        self.clear_tools()
        self.note.set("First click and name each picture. Numerical saves can contain words and pictures.")
        return True

    def save(self):
        super().save()
        if self.note.get().startswith("Saved"):
            self.note.set("Saved unencrypted on this computer. The numerical state includes recoverable words and pictures.")

    def resume(self):
        super().resume()
        if self.read.get() in ("Paused","Loaded") and not self.future:
            self.flag.set("Restored")
            for w in self.samples:
                w.delete("all")
            self.word.set(DEFAULT)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=TAGS,default="C1")
    p.add_argument("--page",type=int,choices=(1,2,3),default=1)
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    try:
        net=Companion(a.model)
    except (OSError,ValueError,AssertionError):
        sys.exit("Missing or changed private weights. See VERBS.md.")
    root=tk.Tk()
    if a.test:
        root.withdraw()
    ui=VerbLab(root,net,page=a.page-1)
    if a.test:
        from verb_test import overview
        ui.testing=True
        try:
            report=overview(ui)
            print(a.model,report)
            if not report["passed"]:
                raise SystemExit(1)
        finally:
            ui.close()
    else:
        root.mainloop()


if __name__=="__main__":
    main()
