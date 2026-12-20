"""Local, in-memory controls for the two stages of try_letter.py."""
from queue import Empty,Queue
from threading import Thread


def worker(factory,base,family,seed,phase,requests,replies):
    try:
        runner=factory(base,family,seed,phase)
    except Exception:
        replies.put(("error","Could not load the verified local model. Check the project data and selected fit."))
        return
    replies.put(("ready",None))
    while True:
        task,data=requests.get()
        if task=="stop":
            return
        try:
            if task=="read":
                i,question,page=data
                result=runner.ask(i,question,page)
            elif task=="answer":
                result=runner.reply(data)
            else:
                raise RuntimeError("Unknown stage")
            replies.put(("record",(task,result,bool(runner.key()))))
        except ValueError:
            replies.put(("invalid","Use a one-line question or instruction of 1 to 72 characters and a page of at most 288. Use plain keyboard letters and punctuation."))
        except Exception:
            replies.put(("error","No result. A model, simulated surface or replay check failed. Close and open a fresh session."))


def show(factory,deck,base,family,seed,phase,encode,check=False):
    import tkinter as tk
    root=tk.Tk()
    root.withdraw()
    root.title("Circuit   /   Writing desk")
    root.resizable(False,False)
    bg="#f3f2ed"
    white="#fffefa"
    navy="#172c36"
    dim="#576970"
    teal="#10685f"
    line="#d1d9d5"
    root.configure(background=bg)
    textfont=("Segoe UI",-14)
    strong=("Segoe UI",-14,"bold")
    small=("Segoe UI",-12)
    cap=("Segoe UI",-12,"bold")
    mono=("Consolas",-14)

    def note(container,message,face=textfont,ink=navy,**kw):
        return tk.Label(container,text=message,font=face,bg=container["bg"],fg=ink,
            justify="left",anchor="w",borderwidth=0,padx=0,**kw)

    def button(cell,title,action,accent=False):
        shade=teal if accent else white
        return tk.Button(cell,text=title,font=strong if accent else small,bg=shade,
            activebackground=navy,activeforeground=white,fg=white if accent else navy,
            padx=11,pady=5,bd=0,highlightthickness=1,highlightbackground=line,
            cursor="hand2",command=action,disabledforeground="#9eaaa6")

    def field(cell,multiline=False):
        style=dict(font=mono,fg=navy,bg=white,highlightthickness=1,highlightbackground=line,
            highlightcolor=teal,exportselection=False,bd=0,relief="flat",insertbackground=navy)
        item=(tk.Text(cell,wrap="word",height=6,width=28,undo=False,padx=6,pady=4,**style)
              if multiline else tk.Entry(cell,width=28,**style))
        item.pack(fill="x",pady=(4,8),ipady=0 if multiline else 6)
        for key in ("<<Paste>>","<<PasteSelection>>","<<Copy>>","<<Cut>>"):
            item.bind(key,lambda ev:"break")
        return item

    def frame(parent,ink=bg):
        return tk.Frame(parent,bg=ink,bd=0)

    def fill(field,text,para=False):
        first,last=("1.0","end") if para else (0,"end")
        field.delete(first,last)
        field.insert(first,text)

    bar=frame(root)
    bar.pack(fill="x",padx=21,pady=(13,11))
    note(bar,"Writing desk",("Georgia",-28)).pack(side="left")
    names={"balladlarge":"52M circuit","briefbase":"5M circuit","equalres":"5M residual GRU"}
    kind="revised practice" if phase=="after" else "earlier practice"
    note(bar,f"    /    {names[family]}    ·    seed {seed}    ·    {kind}",textfont,dim).pack(side="left",pady=(6,0))
    note(bar,"OFFLINE SIMULATION",cap,teal).pack(side="right")

    body=frame(root)
    body.pack(padx=21,anchor="nw")
    left=frame(body)
    left.pack(side="left",anchor="n")
    view=tk.Canvas(left,width=800,height=450,highlightthickness=0,bg=navy)
    view.pack()
    view.create_text(400,184,text="An answer in two steps",fill=white,font=("Georgia",-29))
    view.create_text(400,233,text="First ask about the page. Then tell the circuit how to reply.",
        fill="#c2dad5",font=("Segoe UI",-16))
    view.create_text(400,265,text="Try the opposite request from the very same pause.",
        fill="#c2dad5",font=("Segoe UI",-16))

    state=frame(left,white)
    state.pack(fill="x")
    signal=note(state,"Loading local model…",strong,wraplength=568)
    signal.pack(side="left",padx=12,pady=12)
    clock=note(state,"",mono,dim)
    clock.pack(side="right",padx=12)
    progress=tk.Canvas(left,height=3,bd=0,highlightthickness=0,bg=line)
    progress.pack(fill="x")
    bar_id=progress.create_rectangle(0,0,0,3,width=0,fill=teal)
    transport=frame(left)
    transport.pack(fill="x",pady=(10,0))
    result=note(left,"",strong,teal,wraplength=790)
    result.pack(fill="x",pady=(8,0))
    side=frame(body)
    side.pack(side="left",padx=(20,0),anchor="n")
    top=frame(side)
    top.pack(fill="x")
    title=note(top,"",cap,teal)
    title.pack(side="left",anchor="center")
    note(side,"Page in Files",strong).pack(anchor="w",pady=(9,0))
    paper=field(side,True)
    note(side,"Your question",strong).pack(anchor="w")
    first=field(side)
    before=frame(side)
    before.pack(fill="x",pady=(0,12))
    frame(side,line).pack(fill="x",ipady=1)
    note(side,"02   /   DELIVERY",cap,teal).pack(anchor="w",pady=(14,4))
    note(side,"Your next message",strong).pack(anchor="w")
    second=field(side)
    examples=frame(side)
    examples.pack(fill="x")
    last=frame(side)
    last.pack(fill="x",pady=(9,4))
    tip=note(side,"Choose a preset or type your own. Presets fill the message only. The model can choose the wrong tool.",
             small,dim,wraplength=280)
    tip.pack(anchor="w",pady=(6,0))

    foot=frame(root)
    foot.pack(fill="x",padx=21,pady=(11,14))
    note(foot,"The moving pointer is a replay of the model’s signals. Each new reading starts a separate trial. Nothing goes to your desktop.",
         small,dim).pack(side="left")

    inbox,outbox=Queue(),Queue()
    play=None
    task=""
    index=0
    pending=False
    loaded=False
    busy=False
    paused=False
    pace=4
    journal=[]
    closing=False
    reading=None

    def buttons():
        free=loaded and not busy and (play is None or play.finished)
        change="normal" if free else "disabled"
        branch="normal" if free and pending else "disabled"
        for b in (prev,nxt,go):
            b.configure(state=change)
        for b in (ink,typekeys,wait,send,second):
            b.configure(state=branch)
        for x in (first,paper):
            x.configure(state=change)
        pause.configure(state="normal" if play is not None and not busy and not play.finished else "disabled",
                        text="Continue" if paused else "Pause")
        finish.configure(state=pause["state"])
        again.configure(state="normal" if free and play is not None else "disabled")

    def preset(which):
        second.configure(state="normal")
        fill(second,deck[index]["requests"][which])

    def scene(which):
        nonlocal index,pending,play
        index=which%len(deck)
        pending=False
        play=None
        journal.clear()
        title.configure(text=f"01   /   PAGE {index+1:02d} OF {len(deck)}")
        fill(first,deck[index]["source"]["prompt"])
        fill(paper,deck[index]["source"]["body"],True)
        preset(0)
        if loaded:
            clock.configure(text="")
            progress.coords(bar_id,0,0,0,3)
            view.delete("all")
            view.create_text(400,218,text="Ready to read the next page.",fill=white,font=("Georgia",-24))
            signal.configure(text="Read the page to begin.")
            result.configure(text="")
        buttons()

    def run(which):
        nonlocal busy,task,play,pending,reading
        if busy or not loaded or (play is not None and not play.finished):
            return
        if which=="answer":
            invalidate()
        if which=="answer" and not pending:
            return
        if which=="read":
            request=(index,first.get(),paper.get("1.0","end-1c").replace("\n"," "))
            reading=request
            journal.clear()
            pending=False
        else:
            request=second.get()
        task=which
        play=None
        busy=True
        result.configure(text="")
        signal.configure(text="Running the circuit on the page…" if which=="read" else "Trying the new request from the saved pause…")
        clock.configure(text="")
        progress.coords(bar_id,0,0,0,3)
        buttons()
        inbox.put((which,request))

    def replay():
        nonlocal paused
        play.reset()
        paused=False
        result.configure(text="")
        buttons()
        draw()

    def slow():
        nonlocal paused
        paused=not paused
        buttons()

    def skip():
        nonlocal paused
        play.move(len(play.tape))
        paused=False
        draw()

    def speed():
        nonlocal pace
        pace={4:12,12:1,1:4}[pace]
        fast.configure(text=str(pace)+"×")

    def draw():
        view.delete("all")
        image=tk.PhotoImage(data=encode(play.image()),format="PPM")
        view.create_image(0,0,image=image,anchor="nw")
        view.current=image
        n=len(play.tape)
        progress.coords(bar_id,0,0,800*play.position/max(n,1),3)
        clock.configure(text=f"{play.position:,} / {n:,} ticks")
        signal.configure(text=play.summary() if not play.finished else play.finish)
        if play.finished:
            result.configure(text="     ·     ".join(journal[-3:]) if journal else
                "Try three messages from the same pause. Editing the page starts a new trial." if pending else
                "This was an unassisted attempt. Try another page or wording.")
            buttons()

    def invalidate(event=None):
        nonlocal pending
        if pending:
            if reading!=(index,first.get(),paper.get("1.0","end-1c").replace("\n"," ")):
                pending=False
                signal.configure(text="Page or question changed. Read it again to create a new pause.")
                buttons()

    def receive():
        nonlocal loaded,busy,play,pending,paused
        try:
            status,payload=outbox.get_nowait()
        except Empty:
            return
        busy=False
        if status=="ready":
            loaded=True
            signal.configure(text="Ready. Ask about the first page or change the example.")
        elif status=="record":
            kind,play,pending=payload
            paused=False
            if kind=="answer":
                label={"Proposed pen":"pen","Proposed keyboard":"keys","Proposed wait":"wait",
                       "Proposed Files":"Files"}.get(play.title,"?")
                printed=("    "+repr(play.word)[:19]) if play.word else ""
                journal.append(str(len(journal)+1)+".  "+label+printed)
            draw()
        else:
            if status=="error":
                loaded=False
            signal.configure(text=payload)
        buttons()

    def tick():
        if closing:
            return
        receive()
        if play is not None and not paused and not play.finished:
            play.move(pace)
            draw()
        root.after(20,tick)

    def exit_session():
        nonlocal closing
        closing=True
        inbox.put(("stop",None))
        root.destroy()

    prev=button(top,"‹",lambda:scene(index-1))
    nxt=button(top,"›",lambda:scene(index+1))
    nxt.pack(side="right")
    prev.pack(side="right",padx=4)
    go=button(before,"Read & pause",lambda:run("read"),True)
    go.pack(fill="x")
    ink=button(examples,"Pen",lambda:preset(0))
    typekeys=button(examples,"Keyboard",lambda:preset(1))
    wait=button(examples,"Wait",lambda:preset(2))
    for key in (ink,typekeys,wait):
        key.pack(side="left",padx=(0,6))
    send=button(last,"Try this message",lambda:run("answer"),True)
    send.pack(fill="x")
    pause=button(transport,"Pause",slow)
    again=button(transport,"Replay",replay)
    finish=button(transport,"Show end",skip)
    fast=button(transport,"4×",speed)
    for ctl in (pause,again,finish,fast):
        ctl.pack(side="left",padx=(0,7))
    note(transport,"Latest proposed tools below",small,dim).pack(side="right",anchor="center")
    for edit in (first,paper):
        edit.bind("<KeyRelease>",invalidate)
    first.bind("<Return>",lambda e:run("read"))
    second.bind("<Return>",lambda e:run("answer"))
    root.protocol("WM_DELETE_WINDOW",exit_session)
    scene(0)
    if check:
        # No live input or desktop capture. The window remains withdrawn.
        outbox.put(("ready",None))
        receive()
        scene(1)
        assert index==1 and second["state"]=="disabled"
        scene(0)
        run("read")
        assert inbox.get_nowait()==("read",(0,deck[0]["source"]["prompt"],deck[0]["source"]["body"]))
        assert send["state"]=="disabled"
        outbox.put(("invalid","Test only"))
        receive()
        assert go["state"]=="normal"
        pending=True
        buttons()
        preset(1)
        run("answer")
        assert inbox.get_nowait()==("answer",deck[0]["requests"][1])
        outbox.put(("invalid","Test only"))
        receive()
        fill(first,"Changed")
        invalidate()
        assert not pending and send["state"]=="disabled"
        class Sample:
            # Receiver-only display check on a synthetic 800 by 450 frame.
            def __init__(self):
                self.tape=range(7)
                self.title="Proposed wait"
                self.word=""
                self.finish="Complete"
                self.reset()

            def reset(self):
                self.position=0

            def move(self,n):
                self.position=min(len(self.tape),self.position+n)

            @property
            def finished(self):
                return self.position==len(self.tape)

            def summary(self):
                return "Sample"

            def image(self):
                import numpy as np
                data=np.full((450,800,3),247,dtype=np.uint8)
                data[10:18,self.position:self.position+8,:]=(120,20,60)
                return data

        outbox.put(("record",("read",Sample(),True)))
        receive()
        assert view.current.width()==800 and view.current.height()==450
        assert view.current.get(1,12)==(120,20,60)
        assert pause["state"]=="normal" and send["state"]=="disabled"
        slow()
        assert paused
        skip()
        assert play.finished and not paused
        assert view.current.get(1,12)==(247,247,247)
        replay()
        assert not play.finished and play.position==0
        skip()
        assert send["state"]=="normal"
        preset(2)
        speed()
        assert pace==12 and second.get()==deck[0]["requests"][2]
        root.update_idletasks()
        print("Private simulator controls verified",root.winfo_reqwidth(),root.winfo_reqheight())
        root.destroy()
        return
    Thread(target=worker,args=(factory,base,family,seed,phase,inbox,outbox),daemon=True).start()
    root.deiconify()
    root.after(20,tick)
    root.mainloop()
