"""Private notebook lab. An in-memory desktop and one frozen BOOKPLATE arm.

User interface values enter the world renderer only. No screen capture,
keyboard injection, user file access by the agent, clipboard or remote calls.
"""
import argparse
from dataclasses import dataclass
from queue import Queue,Empty
from pathlib import Path
import threading
import time
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from try_desk import TryTurn,validate,ppm,LABELS,View
from bookplate_train import restore
from bookplate_cases import FAMILIES,visits,displays,scene,encounter,return_request
from bookplate_world import Reading
from bookplate_run import MOTION,fingerprint
from galley_run import replay


INTRO=tuple(d["prompt"] for d in list(visits())[:3])
ASK=tuple(list(displays())[i]["prompt"] for i in (0,3,6))
QUICK=(INTRO[0],*ASK,INTRO[1],INTRO[2])
TABS=("Write","Chat","Still","Files")
MODES=("Latest draft","Sample A","Sample B","Blank")
SAMPLE=tuple(d["body"] for d in list(displays())[:2])


@dataclass
class State:
    page:object=None
    cursor:tuple|None=None
    visit:int=0
    draft:str=""


def visible(prev,mode):
    if mode==0:
        return prev.draft
    return SAMPLE[mode-1] if mode in (1,2) else ""


class Trial(TryTurn):
    def __init__(self,actor,bank,previous,message,mode,layout=None):
        self.actor=actor
        self.previous=previous
        self.message=validate(message)
        self.m=actor.ready(previous.page)
        if layout is None:
            layout=scene(96+previous.visit,True)
        self.world=Reading(bank,layout,message,visible(previous,mode),cursor=previous.cursor)
        self.when=0
        self.page=None
        self.next=None
        self.status="Reading the user line"
        self.completed=False
        self.tail=self.pieces=0
        self.touched=0

    def finish(self,reason,page=None):
        self.status=reason
        self.completed=True
        if page is not None and not self.world.down:
            paper=self.previous.draft
            if self.world.done and self.world.opened==0:
                paper=self.world.text
            self.next=State(page,(self.world.x,self.world.y),self.previous.visit+1,paper)

    @torch.inference_mode()
    def step(self):
        assert not self.completed
        if self.page is not None:
            return super().step()
        w=self.world
        cmd,self.m=self.actor.move(w.frame(),self.m)
        w.step(cmd)
        if not self.touched and w.edge==1:
            self.touched=w.time
        cap=self.touched+MOTION if w.viewing else MOTION
        if self.m.closed and not w.down or w.time>=cap:
            self.page=self.actor.join(w.frame(),self.m)
            if self.page is None:
                if self.m.closed==1:
                    self.finish("Stopped in Files" if w.viewing else "Stayed still",self.m.page)
                else:
                    self.finish({2:"Could not read",3:"Lost the window",
                       4:"Lost a title or corner",5:"Window did not match"}.get(
                       self.m.closed,"Navigation timed out"))
            else:
                self.pieces=1
                self.when=w.time
                self.status="Opening "+TABS[w.opened]
        elif self.m.choice>=0:
            self.status=("From Files to " if w.viewing else "Moving to ")+TABS[self.m.choice]
        return cmd


def load(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        actor,bank,_=restore(root,family,seed,"live")
    return actor,bank


def verify(root,family,seed):
    """Compare the unassisted interaction to all three first reference conditions."""
    from hashlib import sha256
    import json
    actor,bank=load(root,family,seed)
    path=root/("v2bookplatebooklive"+family+str(seed))
    start=State()
    for i,d in enumerate(list(displays())[:3]):
        tape=[]
        job=Trial(actor,bank,replay(start),d["prompt"],i+1,encounter(0))
        assert job.world.content==d["body"]
        witness=job.world.frame()
        if i:
            assert np.array_equal(witness,origin)
        else:
            origin=witness.copy()
        while not job.completed:
            a=job.step()
            if a is not None:
                tape.append(a)
        data=np.asarray(tape,dtype=np.float32)
        label="exam0_0"+d["view"]
        old=json.loads((path/(label+".json")).read_bytes())
        assert sha256(data.tobytes()).hexdigest()==old["trace"]
        assert sha256(job.view().output.encode()).hexdigest()==old["text"]
        assert job.world.time==len(data) and not job.world.down
        if job.next is not None:
            assert job.next.draft==""
            previous=replay(job.next)
            assert fingerprint(previous.page)==fingerprint(job.next.page)
            reader=Trial(actor,bank,previous,QUICK[0],0)
            assert reader.world.content==""
        print(i,job.status,len(data),len(job.world.text),flush=True)


def process(root,family,seed,events,results,stop):
    try:
        actor,bank=load(root,family,seed)
        prev=State()
        saved=None
        job=None
        pause=False
        stride=16
        stamp=0.
        results.put(("ready",None))
        while not stop.is_set():
            try:
                k,value=events.get(timeout=.1 if job is None or pause else 0)
                if k=="start" and job is None:
                    job=Trial(actor,bank,prev,*value)
                    results.put(("view",job.view()))
                    stamp=time.monotonic()
                elif k=="pause":
                    pause=value
                elif k=="stride":
                    stride=value
                elif k=="reset":
                    prev=State()
                    saved=job=None
                    pause=False
                    results.put(("ready",None))
                elif k=="remember" and job is None:
                    saved=replay(prev)
                    results.put(("saved",prev.draft))
                elif k=="rewind" and job is None and saved is not None:
                    prev=replay(saved)
                    results.put(("restored",prev.draft))
                continue
            except Empty:
                if job is None or pause:
                    continue
            job.step()
            if job.completed:
                if job.next:
                    prev=job.next
                results.put(("end",(job.view(),prev.draft)))
                job=None
            elif job.world.time%stride==0:
                if stop.wait(max(0,.024-(time.monotonic()-stamp))):
                    break
                stamp=time.monotonic()
                if results.empty():
                    results.put(("view",job.view()))
    except Exception as e:
        results.put(("error",type(e).__name__))

def window(root,family,seed,check=False):
    import tkinter as tk
    from tkinter import ttk
    w=tk.Tk()
    w.withdraw()
    w.title("Circuit notebook  /  Offline experiment")
    bg="#f3f4ef"
    white="#ffffff"
    ink="#132f39"
    dim="#38545e"
    sea="#066357"
    pale="#e1ebe6"
    w.configure(bg=bg)
    main=tk.Frame(w,bg=bg,padx=14,pady=10)
    main.pack(fill="both",expand=True)

    def font(size=10,bold=False):
        return ("Segoe UI",size,"bold" if bold else "normal")

    def band(parent,space=3):
        f=tk.Frame(parent,bg=parent["bg"])
        f.pack(fill="x",pady=space)
        return f

    def label(parent,text,size=10,color=dim,bold=False):
        return tk.Label(parent,bg=parent["bg"],fg=color,text=text,font=font(size,bold),anchor="w")

    def button(parent,text,action,strong=False):
        return tk.Button(parent,text=text,command=action,relief="flat",font=font(10,True),
               padx=11,pady=5,bd=0,takefocus=True,bg=sea if strong else pale,fg="white" if strong else ink,
               activebackground=ink,activeforeground=white,cursor="hand2")

    def no_clipboard(field):
        for command in ("<<Copy>>","<<Cut>>","<<Paste>>","<<PasteSelection>>"):
            field.bind(command,lambda e:"break")

    title=band(main,0)
    label(title,"Circuit notebook",18,ink,True).pack(side="left")
    label(title,"   /   "+LABELS[FAMILIES.index(family)]+"   ·   seed "+str(seed)).pack(side="left")
    label(title,"PRIVATE SIMULATION",9,sea,True).pack(side="right")
    body=band(main,6)
    frame=tk.Canvas(body,width=800,height=450,bg=ink,highlightthickness=0)
    frame.pack(side="left",anchor="n")
    panel=tk.Frame(body,bg=white,width=288,height=450,padx=13,pady=8)
    panel.pack(side="left",fill="both",expand=True,padx=(10,0))
    panel.pack_propagate(False)
    label(panel,"Current choice",11,ink,True).pack(fill="x")
    meters=[]
    for name in TABS:
        row=band(panel,0)
        label(row,name,9).pack(side="left")
        val=label(row,"—",9,sea,True)
        val.pack(side="right")
        bar=tk.Canvas(row,width=107,height=6,bg=pale,highlightthickness=0)
        bar.pack(side="left",fill="x",expand=True,padx=9)
        meters.append((bar,val))

    def paper(title):
        label(panel,title,10,ink,True).pack(fill="x",pady=(6,2))
        widget=tk.Text(panel,width=24,height=4,bg="#f1f6f4",fg=ink,relief="flat",padx=7,pady=5,
                       font=font(10),wrap="word",state="disabled",exportselection=False)
        widget.pack(fill="both",expand=True)
        no_clipboard(widget)
        return widget

    page=paper("First page in Files")
    output=paper("Current typed text")
    info=band(main)
    status=label(info,"Loading the private circuit…",10,sea,True)
    status.pack(side="left")
    count=label(info,"",9)
    count.pack(side="right")
    messages=band(main)
    entry=tk.Entry(messages,font=font(12),relief="solid",bd=1,fg=ink,exportselection=False)
    entry.pack(side="left",fill="x",expand=True,ipady=5)
    no_clipboard(entry)
    events=Queue()
    results=Queue()
    stop=threading.Event()
    saved=paused=False
    latest=State()

    def content(widget,text,at_end=False):
        widget.configure(state="normal")
        widget.delete("1.0","end")
        widget.insert("1.0",text)
        widget.see("end" if at_end else "1.0")
        widget.configure(state="disabled")

    def render_page(event=None):
        from bookplate_cases import sheet
        content(page,sheet(visible(latest,mode.current())))

    def enable(state):
        nonlocal paused
        paused=False
        for field in (entry,run,mark,*examples):
            field.configure(state="normal" if state=="ready" else "disabled")
        restore_button.configure(state="normal" if state=="ready" and saved else "disabled")
        mode.configure(state="readonly" if state=="ready" else "disabled")
        pause.configure(state="normal" if state=="busy" else "disabled",text="Pause")

    def choose(index):
        entry.delete(0,"end")
        entry.insert(0,QUICK[index])
        entry.focus_set()

    def start(event=None):
        if entry["state"]!="normal":
            return
        try:
            txt=validate(entry.get())
        except ValueError as e:
            status.configure(text=str(e))
            return
        enable("busy")
        events.put(("start",(txt,mode.current())))

    def control(what):
        enable("wait")
        events.put((what,None))

    def hold():
        nonlocal paused
        paused=not paused
        events.put(("pause",paused))
        pause.configure(text="Continue" if paused else "Pause")

    run=button(messages,"Send to simulator",start,True)
    run.pack(side="left",padx=(7,0))
    pause=button(messages,"Pause",hold)
    pause.pack(side="left",padx=(5,0))
    button(messages,"Clear all",lambda:control("reset")).pack(side="left",padx=(5,0))
    entry.bind("<Return>",start)
    w.bind("<Escape>",lambda e:control("reset"))
    bar=band(main)
    examples=[]
    label(bar,"Try",9,dim,True).pack(side="left",padx=(0,5))
    for i,name in enumerate(("Write a story","Name","Job","Item","Wait","Silence")):
        b=button(bar,name,lambda j=i:choose(j))
        b.pack(side="left",padx=(0,4))
        examples.append(b)
    choose(0)
    speed=ttk.Combobox(bar,values=("1 tick","8 ticks","16 ticks","64 ticks"),state="readonly",width=9)
    speed.current(2)
    speed.bind("<<ComboboxSelected>>",lambda e:events.put(("stride",(1,8,16,64)[speed.current()])))
    speed.pack(side="right")
    label(bar,"Display every",9).pack(side="right",padx=6)
    test=band(main)
    label(test,"Show in Files",9,dim,True).pack(side="left",padx=(0,8))
    mode=ttk.Combobox(test,values=MODES,width=14,state="readonly")
    mode.current(0)
    mode.bind("<<ComboboxSelected>>",render_page)
    mode.pack(side="left")
    mark=button(test,"Keep this state",lambda:control("remember"))
    mark.pack(side="left",padx=(12,4))
    restore_button=button(test,"Restore",lambda:control("rewind"))
    restore_button.pack(side="left")
    label(test,"Restore, change the page and ask the same question.",9).pack(side="left",padx=12)
    label(main,"Up to 72 printable ASCII characters. Nothing is saved to disk. The model can "
          "make mistakes or act when asked to wait. Esc clears this session.",9).pack(fill="x",pady=(5,0))

    def blank():
        frame.delete("all")
        frame.create_text(400,192,text="One question. Three different pages.",font=font(18,True),fill=white)
        frame.create_text(400,232,text="Try a story, then ask about the name on the page.",
                          font=font(11),fill="#cae1db")
        for m,v in meters:
            m.delete("all")
            v.configure(text="—")
        count.configure(text="")
        content(output,"")
        render_page()

    def show(v):
        image=tk.PhotoImage(data=v.pixels,format="PPM")
        frame.delete("all")
        frame.create_image(0,0,image=image,anchor="nw")
        frame.current=image
        status.configure(text=v.status)
        count.configure(text=f"{v.time:,} ticks    {v.pressed:,} presses    {v.misses} dropped    {len(v.output):,} characters")
        for j,(meter,amount) in enumerate(meters):
            amount.configure(text=("●  " if v.choice==j else "")+f"{v.levels[j]:.1%}")
            meter.delete("all")
            meter.create_rectangle(0,0,v.levels[j]*meter.winfo_width(),6,fill=sea,width=0)
        content(output,v.output,True)

    def pump():
        nonlocal saved
        try:
            while True:
                what,value=results.get_nowait()
                if what=="view":
                    show(value)
                elif what=="end":
                    show(value[0])
                    latest.draft=value[1]
                    render_page()
                    enable("ready")
                    entry.select_range(0,"end")
                    entry.focus_set()
                elif what=="error":
                    enable("wait")
                    status.configure(text="Stopped. Verify the local setup ("+value+").")
                else:
                    saved=what!="ready"
                    latest.draft=value or ""
                    if not saved:
                        mode.current(0)
                    if what!="saved":
                        blank()
                    enable("ready")
                    status.configure(text={"saved":"State kept in memory","restored":"Circuit and draft restored",
                            "ready":"Ready for a new conversation"}[what])
        except Empty:
            w.after(20,pump)

    def close():
        stop.set()
        w.destroy()

    w.protocol("WM_DELETE_WINDOW",close)
    enable("wait")
    blank()
    if check:
        results.put(("ready",None))
        pump()
        w.update_idletasks()
        assert entry.get()==QUICK[0]
        mode.current(1)
        render_page()
        assert page.get("1.0","end-1c")==SAMPLE[0]
        choose(2)
        start()
        assert events.get_nowait()==("start",(ASK[1],1))
        hold()
        assert events.get_nowait()==("pause",True)
        results.put(("end",(View(ppm(np.zeros((450,800,3),np.uint8)),"","Hi","Test",(.2,.3,.4,.1),
                                   2,7,0,4,True),"new")))
        results.put(("saved","new"))
        pump()
        assert restore_button["state"]=="normal" and output.get("1.0","end-1c")=="Hi"
        control("rewind")
        assert events.get_nowait()==("rewind",None)
        results.put(("restored","old"))
        pump()
        mode.current(0)
        render_page()
        assert page.get("1.0","end-1c")=="old"
        control("reset")
        assert events.get_nowait()==("reset",None)
        results.put(("ready",None))
        pump()
        assert not saved and not latest.draft
        print("Hidden notebook passed",w.winfo_reqwidth(),w.winfo_reqheight(),flush=True)
        close()
        return
    threading.Thread(target=process,args=(root,family,seed,events,results,stop),daemon=True).start()
    w.deiconify()
    pump()
    w.mainloop()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--family",choices=FAMILIES,default=FAMILIES[0])
    cli.add_argument("--seed",choices=(1,2,3),type=int,default=1)
    choice=cli.add_mutually_exclusive_group()
    choice.add_argument("--ui-check",action="store_true")
    choice.add_argument("--verify",action="store_true")
    opt=cli.parse_args()
    if opt.verify:
        verify(opt.root,opt.family,opt.seed)
    else:
        window(opt.root,opt.family,opt.seed,opt.ui_check)
