"""A simulator for reading, switching subjects and issuing typed replies.

No outside device control. All chat is confined to this process. The control strip
changes which *owner message* to offer. It cannot read or alter a model reply.
UI adapted from loomroom, simulator session and worker reused directly.
"""
from pathlib import Path
import sys
from queue import Queue,Empty
from threading import Thread,Event
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loomroom as room
from loomroom import worker,condition,ppm,line
import reed_run as bench
from reed_run import np,torch,PLAN


def window(home,seed,arm,layout_only=False,*,samples=None,run_worker=worker,validate=line):
    import tkinter as tk
    from tkinter import font as tkfont
    from tkinter.scrolledtext import ScrolledText
    root=tk.Tk()
    root.withdraw()
    root.title("Circuit V2.5   /   Conversation lab")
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
    label(top,"   /   V2.5     •     "+arm.upper()+"   "+str(seed),15,False,muted).pack(side="left")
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
    cases=bench.worlds.plans(seed)[:16]if samples is None else samples
    selected=0
    prompts=cases[0]["turns"]
    labels=dict(demo="Example",request="Request",cancel="Withdraw",again="Resume",account="Facts",pick="Choose",holder="Who",place="Where",aside="Interrupt",story="Story",stop="Withdraw",
                route="Route",facts="Links",withdraw="Withdraw")
    slots=max(6,max(len(v["turns"])for v in cases))
    assert slots<=8
    # Display labels here are study directions to a human, never observations.
    pager=tk.Frame(page,bg=bg)
    pager.pack(fill="x",pady=(6,0))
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
        if selector is not None:selector.configure(state="readonly"if ok else"disabled")

    def example(k):
        if busy:return
        if k>=len(prompts):return
        entry.delete(0,"end")
        entry.insert(0,prompts[k][1])
        entry.icursor(0)
        entry.xview_moveto(0)
        message("Example loaded. Edit it or press Show to present it as pixels.")

    def start(event=None):
        nonlocal draft
        if busy:return
        try:msg=validate(entry.get().strip())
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
    def change(j):
        nonlocal selected,prompts
        if busy:return
        selected=j%len(cases)
        opt=cases[selected]
        prompts=opt["turns"]
        if selector is None:
            title.configure(text=f"Visit {selected+1} / {len(cases)}     {opt['panel'].title()}   ·   {('A','B')[selected%2]}")
        else:selector.current(selected)
        for k,btn in enumerate(quick):
            btn.pack_forget()
            if k<len(prompts):
                btn.configure(text=str(k+1)+"  "+labels[prompts[k][0]])
                btn.pack(side="left",padx=(0,6))
        clear()

    quick=[]
    for k in range(slots):
        name=str(k+1)+"  "+labels[prompts[k][0]]if k<len(prompts)else""
        control=button(choices,name,lambda k=k:example(k))
        quick.append(control)
        if name:control.pack(side="left",padx=(0,6))
        toggles.append(control)
    previous=button(pager,"‹  Previous",lambda:change(selected-1))
    previous.pack(side="left")
    selector=None
    if samples is None:
        title=label(pager,"Visit 1 / 16     Ordinary   ·   A",13,True,teal)
        title.pack(side="left",padx=14)
    else:
        from tkinter import ttk
        selector=ttk.Combobox(pager,values=[z["name"]for z in cases],width=30,height=13,
                font=("Segoe UI",-14),state="readonly",exportselection=False)
        selector.current(0)
        selector.bind("<<ComboboxSelected>>",lambda e:change(selector.current()))
        selector.pack(side="left",padx=12)
    onward=button(pager,"Next  ›",lambda:change(selected+1))
    onward.pack(side="left")
    toggles.extend((previous,onward))
    label(pager,"Changing visits clears the chat. Each example loads one editable line.",13,False,muted).pack(side="right")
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
        # Every direction, including the extra story and interruption turns,
        # must show the right prompt without sending it. Only reset is enqueued.
        for j in range(len(cases)):
            assert selected==j
            root.update_idletasks()
            assert (3 if samples is not None else 5)<=len(prompts)<=slots
            assert choices.winfo_reqwidth()<=1200
            if selector is not None:assert selector.current()==j
            for k,z in enumerate(prompts):
                quick[k].invoke()
                assert entry.get()==z[1]and tasks.empty()
            onward.invoke()
            assert busy and tasks.get_nowait()==""
            notices.put(("reset",None))
            pump()
            assert not entry.get()
        assert selected==0
        previous.invoke()
        assert tasks.get_nowait()==""and selected==len(cases)-1
        notices.put(("reset",None))
        pump()
        if selector is not None:
            selector.current(2)
            selector.event_generate("<<ComboboxSelected>>")
            assert selected==2 and tasks.get_nowait()==""
        print("REEDROOM hidden widget check",root.winfo_reqwidth(),root.winfo_reqheight(),len(cases),"visits checked")
        close()
        return
    root.update_idletasks()
    root.minsize(root.winfo_reqwidth(),root.winfo_reqheight())
    root.deiconify()
    thread=Thread(target=run_worker,args=(home,seed,arm,tasks,notices,frames,stop,shutdown),daemon=False)
    thread.start()
    root.after(34,pump)
    root.mainloop()
    thread.join()


def main():
    import argparse
    assert sys.flags.isolated and not sys.flags.optimize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("mode",choices=("check","layout","open"))
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("arm",choices=tuple(PLAN))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # The older UI expects a module-level backend. Set it before creating any
    # objects or starting background workers, only in this isolated process.
    assert room.bench.Desk is bench.Desk
    assert issubclass(room.WindowDesk,bench.Desk)
    if args.mode!="layout":
        root=bench.paths(args.home,args.seed,args.arm)
        result=bench.read(root/"exam0.json")["proof"]
        assert result==bench.read(root/"repeat0.json")["proof"]
        assert result["identity"]==bench.read(root/"check.json")
    room.bench=bench
    if args.mode=="check":
        with torch.no_grad():room.check(args.home,args.seed,args.arm)
        print("REEDROOM",args.seed,args.arm,"simulator verified")
    else:window(args.home,args.seed,args.arm,args.mode=="layout")


if __name__=="__main__":main()
