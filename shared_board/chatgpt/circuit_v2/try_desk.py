"""Try the actual frozen visual keyboard in memory. No real input or capture.

The view shows a copy of the simulator. Neither the controls nor the scrollback
are in the loop. All the policy ever sees is Menu.frame(). No messages saved.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_cases import scene,visits,FAMILIES
from doorway_run import CAP,TICKS,WORDS
from doorway_world import Menu
from doorway_train import restore

CHOICES=("Write","Chat","Still")
LABELS=("52M circuit","5M circuit","5M GRU")
EXAMPLES=tuple(d["prompt"] for d in list(visits())[:3])


def validate(message):
    if not (message.strip() and message.isascii() and message.isprintable() and len(message)<=72):
        raise ValueError("Use 1 to 72 printable English keyboard characters on one line.")
    return message


@dataclass
class Continuity:
    page: object=None
    cursor: tuple|None=None
    visit: int=0


@dataclass
class View:
    pixels: bytes
    message: str
    output: str
    status: str
    levels: tuple
    choice: int
    time: int
    misses: int
    pressed: int
    done: bool


def ppm(rgb):
    assert rgb.shape==(450,800,3) and rgb.dtype==np.uint8
    return b"P6\n800 450\n255\n"+rgb.tobytes()


class TryTurn:
    """A single visible visit on the same recorded desktop as DOORWAY."""
    def __init__(self,actor,bank,previous,message,index=None):
        self.actor=actor
        self.previous=previous
        self.message=validate(message)
        self.m=actor.ready(previous.page)
        n=previous.visit if index is None else index
        self.world=Menu(bank,scene(96+n,True),message,cursor=previous.cursor)
        self.when=0
        self.page=None
        self.next=None
        self.status="Looking at the menu"
        self.completed=False
        self.tail=self.pieces=0

    def view(self):
        w=self.world
        return View(ppm(w.frame()),self.message,w.text,self.status,tuple(self.m.levels.tolist()),
              self.m.choice,w.time,w.dropped,w.attempts,self.completed)

    def finish(self,reason,page=None):
        self.status=reason
        self.completed=True
        if page is not None and not self.world.down:
            self.next=Continuity(page,(self.world.x,self.world.y),self.previous.visit+1)

    @torch.inference_mode()
    def step(self):
        assert not self.completed
        w=self.world
        if self.page is None:
            cmd,self.m=self.actor.move(w.frame(),self.m)
            w.step(cmd)
            if self.m.closed and not w.down or w.time>=CAP:
                self.page=self.actor.join(w.frame(),self.m)
                if self.page is None:
                    if self.m.closed==1:
                        self.finish("Stayed still",self.m.page)
                    else:
                        self.finish({2:"Could not read the line",3:"Menu disappeared",
                               4:"Lost sight of a tile",5:"Window check failed"}.get(
                               self.m.closed,"Reach timed out"))
                else:
                    self.pieces=1
                    self.when=w.time
                    self.status="Opening "+CHOICES[w.opened]
            return cmd
        if w.done and self.tail>=32:
            self.finish("Finished in "+CHOICES[w.opened],self.page)
            return
        if not w.done and (self.page.fault and not w.down or w.time-self.when>=TICKS):
            self.finish("Keyboard check failed" if self.page.fault else "Time limit")
            return
        cmd,change=self.actor.act(w.frame(),self.page)
        if change.rng is not self.page.rng:
            if self.pieces>=WORDS:
                self.finish("Length limit reached")
                return
            self.pieces+=1
        self.page=change
        if w.done:
            self.tail+=1
        w.step(cmd)
        self.status=("Checking the last key" if w.done else
               "Typing in " if w.focus else "Reaching for ")+("" if w.done else CHOICES[w.opened])
        return cmd


def load(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        actor,bank,_=restore(root,family,seed,"live")
    return actor,bank


def verify(root,family,seed):
    """Reperform all three first trials without the controls or an examiner."""
    import json
    from hashlib import sha256
    actor,bank=load(root,family,seed)
    base=root/("v2doorwayvisit"+family+str(seed))
    for i,prompt in enumerate(EXAMPLES):
        actions=[]
        turn=TryTurn(actor,bank,Continuity(),prompt)
        while not turn.completed:
            v=turn.step()
            if v is not None:
                actions.append(v)
        result=turn.view()
        record=json.loads((base/("part0_"+str(i)+".json")).read_bytes())["rows"][0]
        data=np.asarray(actions,dtype=np.float32)
        n=record["ticks"]
        assert record["choice"]==result.choice and record["dropped"]==result.misses
        assert n+record["used"]==result.time==len(data)
        assert sha256(data[:n].tobytes()).hexdigest()==record["actions"]
        assert not turn.world.down
        if record["entered"]:
            name="part0_"+str(i)+"_"+str(i)
            assert sha256(result.output.encode("ascii")).hexdigest()==record["message"]
            assert np.array_equal(np.load(base/(name+".npy"),allow_pickle=False),data)
        else:
            assert not result.output
        print(i,result.status,result.time,len(result.output),result.misses,flush=True)


def worker(root,family,seed,queue,out,stop):
    """Local user messages enter the simulator font renderer, never the actor."""
    try:
        actor,bank=load(root,family,seed)
        previous=Continuity()
        job=None
        pause=False
        stride=16
        stamp=0
        out.put(("ready",None))
        while not stop.is_set():
            try:
                event,arg=queue.get(timeout=.1 if job is None or pause else 0)
                if event=="start" and job is None:
                    job=TryTurn(actor,bank,previous,arg)
                    stamp=time.monotonic()
                    out.put(("show",job.view()))
                elif event=="reset":
                    previous=Continuity()
                    pause=False
                    job=None
                    out.put(("ready",None))
                elif event=="pause":
                    pause=arg
                elif event=="speed":
                    stride=arg
                continue
            except Empty:
                if job is None or pause:
                    continue
            job.step()
            if job.completed:
                if job.next is not None:
                    previous=job.next
                out.put(("complete",job.view()))
                job=None
            elif job.world.time%stride==0:
                if stop.wait(max(0,.024-(time.monotonic()-stamp))):
                    break
                stamp=time.monotonic()
                if out.empty():
                    out.put(("show",job.view()))
    except Exception as e:
        out.put(("error",type(e).__name__))


def window(root,family,seed,check=False):
    import tkinter as tk
    from tkinter import ttk
    win=tk.Tk()
    win.withdraw()
    win.title("Circuit desk    /    Private simulation")
    bg="#f3f3ee"
    ink="#142b35"
    dim="#455e64"
    paper="#ffffff"
    teal="#01665e"
    win.configure(bg=bg)
    def face(size,bold=False):
        return ("Segoe UI",size,"bold" if bold else "normal")
    def line(parent,label,fg=ink,size=10,bold=False,**kw):
        return tk.Label(parent,text=label,fg=fg,bg=parent["bg"],font=face(size,bold),
                        anchor="w",**kw)
    def row(parent,bg=bg,**opts):
        bar=tk.Frame(parent,bg=bg)
        bar.pack(fill="x",**opts)
        return bar
    def button(parent,name,fn,accent=False):
        return tk.Button(parent,text=name,command=fn,font=face(10,True),
             padx=13,pady=6,cursor="hand2",bd=0,relief="flat",takefocus=True,
             fg="white" if accent else ink,bg=teal if accent else "#e1e8e5",
             activeforeground="white",activebackground="#134943")
    outer=tk.Frame(win,bg=bg,padx=18,pady=12)
    outer.pack(fill="both",expand=True)
    head=row(outer,pady=(0,10))
    line(head,"Circuit desk",size=19,bold=True).pack(side="left")
    line(head,"  /  "+LABELS[FAMILIES.index(family)]+"   ·   Seed "+str(seed),dim).pack(side="left")
    line(head,"OFFLINE   /   SIMULATION ONLY",teal,9,True).pack(side="right")
    body=row(outer)
    plate=tk.Frame(body,bg=ink,padx=2,pady=2)
    plate.pack(side="left")
    image=tk.Canvas(plate,width=800,height=450,bg=ink,highlightthickness=0)
    image.pack()
    panel=tk.Frame(body,bg=paper,width=262,height=454,padx=15,pady=14)
    panel.pack(side="left",fill="both",expand=True,padx=(12,0))
    panel.pack_propagate(False)
    line(panel,"Choice signals",size=12,bold=True).pack(fill="x")
    values=[]
    for j,name in enumerate(CHOICES):
        band=row(panel,paper,pady=(4,0))
        line(band,name,dim).pack(side="left")
        val=line(band,"—",teal,bold=True)
        val.pack(side="right")
        meter=tk.Canvas(panel,width=210,height=4,bg="#e8efed",highlightthickness=0)
        meter.pack(fill="x",pady=1)
        values.append((val,meter))
    line(panel,"Visible output",size=12,bold=True).pack(fill="x",pady=(12,4))
    preview=tk.Text(panel,width=24,height=7,font=face(10),state="disabled",wrap="word",
           bg="#f1f6f4",fg=ink,bd=0,padx=8,pady=7,highlightthickness=0,exportselection=False)
    preview.pack(fill="both",expand=True)
    detail=row(outer,pady=7)
    status=line(detail,"Loading the local circuit…",teal,10,True)
    status.pack(side="left")
    stats=line(detail,"",dim,9)
    stats.pack(side="right")
    message=row(outer,pady=(2,5))
    edit=tk.Entry(message,font=face(12),bd=1,relief="solid",fg=ink,exportselection=False)
    edit.pack(side="left",fill="x",expand=True,ipady=6)
    for field in (preview,edit):
        for name in ("<<Paste>>","<<Cut>>","<<Copy>>","<<PasteSelection>>"):
            field.bind(name,lambda event:"break")
    def example(i):
        edit.delete(0,"end")
        edit.insert(0,EXAMPLES[i])
        edit.focus_set()
    example(0)
    controls=row(outer,pady=3)
    queue=Queue()
    out=Queue()
    stop=threading.Event()
    suspended=False
    active=False
    def output(s):
        preview.configure(state="normal")
        preview.delete("1.0","end")
        preview.insert("1.0",s)
        preview.see("end")
        preview.configure(state="disabled")
    def enable(state):
        nonlocal active,suspended
        active=state=="busy"
        suspended=False
        pause.configure(state="normal" if active else "disabled",text="Pause")
        for w in (edit,send,*buttons):
            w.configure(state="normal" if state=="ready" else "disabled")
        reset.configure(state="disabled" if state=="wait" else "normal")
    def start(event=None):
        if active or edit["state"]=="disabled":
            return
        try:
            text=validate(edit.get())
        except ValueError as e:
            status.configure(text=str(e))
            return
        enable("busy")
        queue.put(("start",text))
    def hold():
        nonlocal suspended
        if active:
            suspended=not suspended
            queue.put(("pause",suspended))
            pause.configure(text="Resume" if suspended else "Pause")
    def restart(event=None):
        enable("wait")
        queue.put(("reset",None))
    send=button(message,"Try message",start,True)
    send.pack(side="left",padx=(8,0))
    pause=button(message,"Pause",hold)
    pause.pack(side="left",padx=(6,0))
    reset=button(message,"Reset",restart)
    reset.pack(side="left",padx=(6,0))
    edit.bind("<Return>",start)
    win.bind("<Escape>",restart)
    line(controls,"Examples",dim,9,True).pack(side="left",padx=(0,6))
    buttons=[]
    for j,name in enumerate(("Story","Wait","Silence")):
        b=button(controls,name,lambda k=j:example(k))
        b.pack(side="left",padx=3)
        buttons.append(b)
    rate=ttk.Combobox(controls,values=("1 tick","8 ticks","16 ticks","64 ticks"),width=10,state="readonly")
    rate.current(2)
    rate.pack(side="right")
    rate.bind("<<ComboboxSelected>>",lambda e:queue.put(("speed",(1,8,16,64)[rate.current()])))
    line(controls,"Show every",dim,9).pack(side="right",padx=5)
    line(outer,"One line of up to 72 printable ASCII characters. Each new turn keeps the completed state. "
         "Esc clears it. Messages stay in memory. This prototype can pick the wrong window.",dim,9).pack(fill="x",pady=(5,0))
    def clean():
        image.delete("all")
        image.create_text(400,200,text="A mouse. A keyboard. One screen.",fill="white",font=face(18,True))
        image.create_text(400,241,text="Send a line and watch the model choose where to go.",
                         fill="#d0e5e3",font=face(11))
        output("")
        for val,bar in values:
            val.configure(text="—")
            bar.delete("all")
        stats.configure(text="")
    def show(v):
        photo=tk.PhotoImage(data=v.pixels,format="PPM")
        image.delete("all")
        image.create_image(0,0,anchor="nw",image=photo)
        image.photo=photo
        output(v.output)
        for i,(val,bar) in enumerate(values):
            val.configure(text=("●   " if v.choice==i else "")+f"{v.levels[i]:.1%}")
            bar.delete("all")
            bar.create_rectangle(0,0,bar.winfo_width()*v.levels[i],4,fill=teal,width=0)
        status.configure(text=v.status)
        stats.configure(text=f"{v.time:,} ticks     {v.pressed:,} presses     {v.misses} dropped     {len(v.output):,} characters")
    def pump():
        try:
            while True:
                name,v=out.get_nowait()
                if name=="ready":
                    clean()
                    enable("ready")
                    status.configure(text="Ready for a new conversation")
                    edit.focus_set()
                elif name=="error":
                    enable("wait")
                    status.configure(text="Stopped. Check local files and model version ("+v+").")
                elif name=="complete":
                    show(v)
                    enable("ready")
                    edit.select_range(0,"end")
                    edit.focus_set()
                else:
                    show(v)
        except Empty:
            win.after(20,pump)
    def close():
        stop.set()
        win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)
    clean()
    enable("wait")
    if check:
        out.put(("ready",None))
        pump()
        win.update_idletasks()
        assert edit.get()==EXAMPLES[0] and edit["state"]=="normal"
        start()
        assert active and queue.get_nowait()==("start",EXAMPLES[0])
        hold()
        assert suspended and queue.get_nowait()==("pause",True)
        show(View(ppm(np.zeros((450,800,3),np.uint8)),"","Hello","Test",(.7,.2,.1),0,3,0,1,False))
        assert image.photo.width()==800 and preview.get("1.0","end-1c")=="Hello"
        restart()
        assert queue.get_nowait()==("reset",None)
        print("Hidden window passed",win.winfo_reqwidth(),win.winfo_reqheight())
        close()
        return
    threading.Thread(target=worker,args=(root,family,seed,queue,out,stop),daemon=True).start()
    win.deiconify()
    pump()
    win.mainloop()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--family",choices=FAMILIES,default=FAMILIES[0])
    p.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--ui-check",action="store_true")
    opt=p.parse_args()
    if opt.verify:
        verify(opt.root,opt.family,opt.seed)
    else:
        window(opt.root,opt.family,opt.seed,opt.ui_check)
