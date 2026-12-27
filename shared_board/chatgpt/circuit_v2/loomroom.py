"""An in-memory view of the current electrical writer in its simulated keyboard.

All input to the policy travels through Desk.frame(). There is no host device
adapter, clipboard, browser, mouse listener, network service, or saved chat.
"""
from pathlib import Path
from queue import Queue,Empty,Full
from threading import Event,Thread
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loomdesk_run as bench
from loomdesk_run import torch,np


class Abandon(Exception):
    """Discard the simulated world, including its button and any queued echoes."""


def line(text):
    if not isinstance(text,str)or not (text.isascii()and text.isprintable()and text.strip()and len(text)<=256):
        raise ValueError("Enter a single line of 1 to 256 plain English keyboard characters.")
    if len(text.split())>52:
        raise ValueError("Keep the message to 52 words or fewer.")
    return text


def load(home,seed,arm):
    d=bench.paths(home,seed,arm)
    checks=bench.read(d/"check.json")
    actor,header=bench.load(home,seed,arm)
    pixels,sha=bench.atlas(home)
    assert checks["hash"]==header["hash"]and checks["atlas"]==sha
    assert checks["source"]==bench.scripts(arm)and (checks["seed"],checks["arm"])==(seed,arm)
    assert checks["safety"]==bench.controls(actor,pixels,bench.worlds.history(seed,0))
    return actor,pixels


def settings(k):
    # No scene depends on the contents of an owner's message. These are also
    # the public first simulated visit's display conditions for turns 0..5.
    return dict(scene=bench.worlds.SALT+13*k,face=k%2,delay=16*(k%2),
                scatter=True,phrase="",cancel=False,drop=False)


def ppm(rgb):
    assert rgb.shape==(450,800,3)and rgb.dtype==np.uint8
    return b"P6\n800 450\n255\n"+rgb.tobytes()


class WindowDesk(bench.Desk):
    def frame(self):
        if self.breaker.is_set():raise Abandon()
        screen=super().frame()
        now=monotonic()
        if self.active and (self.emit or now>=self.next_at):
            self.next_at=now+.066
            self.emit=False
            self.display(ppm(screen),self.time,self.applied,self.text,self.done)
        return screen


class Session:
    def __init__(self,actor,pixels):
        self.actor=actor
        self.pixels=pixels
        self.clear()

    def clear(self):
        self.state=self.actor.origin()
        self.desk=None
        self.count=0

    @torch.no_grad()
    def turn(self,message,stop,publish):
        text=line(message)
        try:
            case=settings(self.count)
            if self.desk is None:self.desk=WindowDesk(self.pixels,case,text)
            else:
                assert not self.desk.down and not self.desk.pending
                self.state=bench.gap(self.actor,self.state,self.desk)
                self.desk.post(self.pixels,case,text)
            p=self.desk
            p.breaker=stop
            p.display=publish
            p.next_at=0
            p.emit=True
            self.state,self.desk,row=bench.turn(self.actor,self.state,p,None,self.pixels,False)
            assert p is self.desk and p.active
            if stop.is_set():raise Abandon()
            self.count+=1
            if (not row["up"]or row["pending"]or row["timeout"]or row["issue"]or row["late"]
                    or row["wrong"]or row["early"]or row["double"]or row["missed"]):
                self.clear()
            return row
        except BaseException:
            self.clear()
            raise


def condition(row):
    if row["timeout"]:return "Time limit"
    if row["issue"]==42:return "Could not read the message"
    if row["issue"]:return "Keyboard halted"
    if row["bad"]:return "Restricted symbol blocked"
    if row["submit"]:return "Submitted on the simulated page"
    if row["text"]:return "Unsubmitted draft"
    return "No answer"


def check(home,seed,arm):
    d=bench.paths(home,seed,arm)
    actor,pixels=load(home,seed,arm)
    original=bench.read(d/"exam0.json")["proof"]
    assert original==bench.read(d/"repeat0.json")["proof"]
    turns=bench.worlds.history(seed,0)["turns"]
    assert len(original["turns"])==len(turns)
    trial=Session(actor,pixels)
    frames=[]
    def show(image,tick,press,draft,done):
        assert image.startswith(b"P6\n800 450\n255\n")
        assert len(image)==1080015
        frames.append((tick,press))
    stop=Event()
    for bad in ("","  ","x"*257,"y "*53,"a\nb","\x00","\u2603"):
        try:line(bad)
        except ValueError:pass
        else:raise AssertionError("input filter")
    for k,(_,msg,case)in enumerate(turns):
        assert case==settings(k)
        row=trial.turn(msg,stop,show)
        expected=dict(original["turns"][k])
        expected["snapshot"]=None
        assert row==expected and trial.count==k+1
        assert row["heard"]==msg and row["up"] and not row["pending"]
        if k==0:first=row
    assert len(frames)>=len(turns)
    assert all(x[0]<y[0]for x,y in zip(frames,frames[1:]))
    stop.set()
    try:trial.turn(turns[0][1],stop,show)
    except Abandon:pass
    else:raise AssertionError("ignored manual stop")
    assert trial.desk is None and trial.count==0 and trial.state.working.speech is None
    stop.clear()
    assert trial.turn(turns[0][1],stop,show)==first
    print("LOOMROOM",seed,arm,len(turns),"exact turns including action and state,",
          len(frames),"display samples, stop and new visit passed")


def worker(home,seed,arm,tasks,notices,frames,stop,shutdown):
    def display(*args):
        if shutdown.is_set():raise Abandon()
        try:frames.put_nowait(args)
        except Full:pass
    try:
        with torch.no_grad():
            trial=Session(*load(home,seed,arm))
            notices.put(("ready",None))
            while not shutdown.is_set():
                job=tasks.get()
                if job is None:return
                if job=="":trial.clear();notices.put(("reset",None));continue
                try:
                    row=trial.turn(job,stop,display)
                    notices.put(("done",(row,trial.count)))
                except Abandon:notices.put(("halt",None))
    except Exception:
        notices.put(("failed",None))


def window(home,seed,arm,layout_only=False):
    import tkinter as tk
    from tkinter import font as tkfont
    from tkinter.scrolledtext import ScrolledText
    root=tk.Tk()
    root.withdraw()
    root.title("Circuit V2.5   /   Local typing lab")
    bg="#f4f3ef";ink="#182a35";teal="#006a60";muted="#4b616b";wine="#943d2b"
    root.configure(bg=bg)
    root.option_add("*Font",tkfont.Font(root,family="Segoe UI",size=-14))
    def label(parent,txt,size=14,bold=False,colour=ink,**kw):
        return tk.Label(parent,text=txt,font=("Segoe UI",-size,"bold"if bold else "normal"),
                        fg=colour,bg=bg,anchor="w",**kw)
    def button(parent,txt,command,reverse=False,fg=teal):
        return tk.Button(parent,text=txt,command=command,font=("Segoe UI",-14,"bold"),
                         bg=fg if reverse else "white",fg="white" if reverse else fg,
                         disabledforeground="#869ca3",activebackground="#cbe5df",activeforeground=ink,
                         relief="flat",borderwidth=0,padx=13,pady=7,cursor="hand2")
    page=tk.Frame(root,bg=bg,padx=16,pady=12)
    page.pack(fill="both",expand=True)
    top=tk.Frame(page,bg=bg)
    top.pack(fill="x",pady=(0,8))
    label(top,"Circuit",25,True).pack(side="left")
    label(top,"   /   V2.5     •     "+arm.title()+"   "+str(seed),15,False,muted).pack(side="left")
    label(top,"OFFLINE     /     SIMULATED KEYBOARD",12,True,teal).pack(side="right")
    middle=tk.Frame(page,bg=bg)
    middle.pack(fill="both",expand=True)
    display=tk.Canvas(middle,width=800,height=450,bg=ink,highlightthickness=0)
    display.pack(side="left",anchor="n")
    image=display.create_image(0,0,anchor="nw")
    tip=display.create_text(400,225,text="Checking model and simulator…",
                fill="white",font=("Segoe UI",-18),width=700,justify="center")
    right=tk.Frame(middle,bg=bg)
    right.pack(side="left",fill="both",expand=True,padx=(14,0))
    label(right,"Conversation",17,True).pack(fill="x",pady=(0,5))
    notes=ScrolledText(right,width=34,height=17,font=("Segoe UI",-14),wrap="word",relief="flat",
                fg=ink,bg="white",state="disabled",padx=10,pady=10,exportselection=False)
    notes.pack(fill="both",expand=True)
    notes.tag_configure("label",foreground=teal,font=("Segoe UI",-12,"bold"))
    notes.tag_configure("alert",foreground=wine,font=("Segoe UI",-12,"bold"))
    footer=label(right,"No desktop, files or network.\nUse fictional examples.",13,False,muted,justify="left")
    footer.pack(fill="x",pady=(7,0))
    row=tk.Frame(page,bg=bg)
    row.pack(fill="x",pady=(9,7))
    status=label(row,"Starting…",14,True,teal)
    status.pack(side="left")
    stats=label(row,"",13,False,muted)
    stats.pack(side="right")
    bar=tk.Frame(page,bg=bg)
    bar.pack(fill="x")
    entry=tk.Entry(bar,font=("Segoe UI",-16),relief="flat",bg="white",fg=ink,exportselection=False)
    entry.pack(side="left",fill="x",expand=True,ipady=7)
    choices=tk.Frame(page,bg=bg)
    choices.pack(fill="x",pady=(8,0))
    tasks,notices,frames=Queue(),Queue(),Queue(1)
    stop,shutdown=Event(),Event()
    prompts=bench.worlds.history(seed,0)["turns"]
    busy=False
    draft=None

    def append(name,msg,alert=False):
        notes.configure(state="normal")
        notes.insert("end",name+"\n","alert"if alert else"label")
        notes.insert("end",msg+"\n\n")
        notes.configure(state="disabled")
        notes.see("end")

    def message(txt,problem=False):
        status.configure(text=txt,fg=wine if problem else teal)

    def blank(txt):
        display.itemconfigure(image,image="")
        display.photo=None
        display.itemconfigure(tip,text=txt)

    def available(ok,allow_stop=False):
        nonlocal busy
        busy=not ok
        for el in toggles:el.configure(state="normal"if ok else"disabled")
        halt.configure(state="normal"if allow_stop else"disabled")

    def example(k):
        if busy:return
        entry.delete(0,"end")
        entry.insert(0,prompts[k][1])
        entry.icursor(0)
        entry.xview_moveto(0)
        message("Example loaded. Edit it or press Show to present it as pixels.")

    def start(event=None):
        nonlocal draft
        if busy:return
        try:msg=line(entry.get().strip())
        except ValueError as e:
            message(str(e),True)
            return
        append("YOU",msg)
        entry.delete(0,"end")
        available(False,True)
        draft=msg
        stop.clear()
        stats.configure(text="")
        message("Reading the simulated page…")
        tasks.put(msg)

    def abandon():
        if busy:
            stop.set()
            halt.configure(state="disabled")
            message("Stopping this visit…")

    def clear():
        if busy:return
        entry.delete(0,"end")
        available(False)
        tasks.put("")

    send=button(bar,"Show",start,True)
    send.pack(side="left",padx=(8,0))
    halt=button(bar,"Stop visit",abandon,fg=wine)
    halt.pack(side="left",padx=(8,0))
    reset=button(bar,"New visit",clear)
    reset.pack(side="left",padx=(8,0))
    label(choices,"Try in order",13,True,muted).pack(side="left",padx=(0,10))
    toggles=[entry,send,reset]
    for k,name in enumerate(("1  Facts","2  Who","3  Where","4  Story","5  Recall","6  Withdraw")):
        control=button(choices,name,lambda k=k:example(k))
        control.pack(side="left",padx=(0,6))
        toggles.append(control)
    label(choices,"Blue moves   •   Red presses",13,False,muted).pack(side="right")
    available(False)
    entry.bind("<Return>",start)
    root.bind("<Escape>",lambda e:abandon())

    def pump():
        try:
            frame,tick,n,s,done=frames.get_nowait()
            display.photo=tk.PhotoImage(data=frame,format="PPM",master=root)
            display.itemconfigure(image,image=display.photo)
            display.itemconfigure(tip,text="")
            stats.configure(text=f"Tick {tick:,}     /     {n} presses     /     {len(s)} typed")
            if s and not stop.is_set():message("Typing inside the simulator…")
        except Empty:pass
        try:
            what,value=notices.get_nowait()
            if what=="failed":
                message("Cannot continue. Check the model, receipts and local environment.",True)
                available(False)
                blank("Model unavailable")
                return
            available(True)
            if what=="done":
                row,count=value
                if draft!=row["heard"]:append("READ AS",row["heard"]or"(unreadable)",True)
                label_text="DELIVERED"if row["submit"]else"NO SUBMISSION"
                append(label_text,row["send"]or"(silent)")
                if not row["submit"]and row["text"]:append("UNSENT",row["text"],True)
                info=condition(row)
                if not count:info+=". Visit discarded."
                message(info,bool(row["issue"]or row["bad"]or not count))
                stats.configure(text=f"{row['ticks']:,} ticks     /     {row['applied']} presses     /     {row['typed']} typed")
            else:
                if what=="reset":
                    notes.configure(state="normal")
                    notes.delete("1.0","end")
                    notes.configure(state="disabled")
                if what=="halt":append("STOPPED","The simulation and its memory were reset.",True)
                blank("Write below or choose 1  Facts to start.")
                stats.configure(text="")
                message("Ready for a new visit")
        except Empty:pass
        if not shutdown.is_set():root.after(34,pump)

    def close():
        shutdown.set()
        stop.set()
        tasks.put(None)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW",close)
    if layout_only:
        root.update_idletasks()
        assert not root.winfo_viewable()
        notices.put(("ready",None))
        pump()
        assert not busy
        toggles[3].invoke()
        assert entry.get()==prompts[0][1]and tasks.empty()
        send.invoke()
        assert busy and tasks.get_nowait()==prompts[0][1]
        halt.invoke()
        assert stop.is_set()
        notices.put(("halt",None))
        frames.put((ppm(np.zeros((450,800,3),dtype=np.uint8)),1,0,"",False))
        pump()
        assert not busy and display.photo is None
        reset.invoke()
        assert tasks.get_nowait()==""
        notices.put(("reset",None))
        pump()
        assert not notes.get("1.0","end").strip()
        print("LOOMROOM hidden widget check",root.winfo_reqwidth(),root.winfo_reqheight())
        close()
        return
    root.update_idletasks()
    root.minsize(root.winfo_reqwidth(),root.winfo_reqheight())
    root.deiconify()
    thread=Thread(target=worker,args=(home,seed,arm,tasks,notices,frames,stop,shutdown),daemon=False)
    thread.start()
    root.after(34,pump)
    root.mainloop()
    thread.join()


if __name__=="__main__":
    import argparse
    assert sys.flags.isolated and not sys.flags.optimize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("mode",choices=("check","layout","open"))
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("arm",choices=("focus","mixed"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode=="check":
        with torch.no_grad():check(args.home,args.seed,args.arm)
    else:window(args.home,args.seed,args.arm,args.mode=="layout")
