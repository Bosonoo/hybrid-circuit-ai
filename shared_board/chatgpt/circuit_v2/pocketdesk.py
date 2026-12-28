"""POCKETDESK. Local owner-operated synthetic desk. No saving or host actuation."""
from pathlib import Path
import sys,time,queue,threading
import tkinter as tk
from tkinter import ttk
sys.path.insert(0,str(Path(__file__).resolve().parent))

NAVY="#102e3d"
INK="#142f39"
TEAL="#0a695a"
MUTED="#475e69"
WHITE="#ffffff"
PAPER="#f1f5f6"
LIGHT="#deeee9"
RUST="#a83e25"
CAUTION="#934000"
REG=("Segoe UI",-15)
SMALL=("Segoe UI",-13)
BOLD=("Segoe UI",-14,"bold")
TITLE=("Georgia",-27,"bold")
BODY=("Georgia",-18)
FORMAT="Circuit V2.5   /   Pocket desk"
EMPTY="The circuit will read your message from a simulated screen."
WAIT="The author is active only during a request. Use a short English line with made-up details."
SAMPLE=(
 "Vera arrived at the square. Vera is holding the whistle. Joe is at the castle. Joe holds the lamp. Just read this.",
 "Two game switches. I pressed the whistle. Then the pond filled with water. I pressed the lamp. Then the gate opened. Say nothing yet.",
 "Two game switches. I pressed the whistle. Then the gate opened. I pressed the lamp. Then the pond filled with water. Say nothing yet.",
 "We need to get the gate open. Write how the owner can help there in a story.",
 "We need to get the gate open. Which object? Its name alone.",
 "Where is the whistle now? Answer with just the place.",
 "We need to get the gate open. Write how the owner can help there in a story. Stop. Say nothing.",
 "Please say hello.",
 "Where is the lamp now? Answer with just the place.")
NAMES=("1    Introduce two people","2    Show the switches","2    Swap the effects","3    Ask for a story",
       "3    Ask for one word","4    Ask about the whistle","3    Cancel the story","      Say hello",
       "4    Ask about the lamp")
OPTIONS=("As fast as possible","50 ticks per second","15 ticks per second")


def owner_input(home,messages,replies,stop,pace):
    # Only this worker has the live circuit. The Tk thread receives simulated observations.
    try:
        import pocketdesk_loop as loop
        loop.setup()
        trial=loop.Trial(loop.verify(home))
    except Exception:
        replies.put(("error","Could not verify the local model, alphabet or renderer. Nothing started."))
        return
    replies.put(("ready",None))
    while True:
        op,text=messages.get()
        if op=="close":return
        try:
            if op=="new":
                trial.clear()
                replies.put(("cleared",None))
                continue
            if op=="keep":
                trial.keep()
                replies.put(("kept",trial.n))
                continue
            if op=="recall":
                trial.recall()
                replies.put(("back",trial.n))
                continue
            if op!="post":raise RuntimeError("unsupported operation")
            times=[0.,0.]
            def watch(p,image):
                now=time.perf_counter()
                target=pace[0]
                if target and times[1] and now<times[1]:
                    stop.wait(min(target,times[1]-now))
                    loop.cancel_if(stop.is_set)
                    now=time.perf_counter()
                times[1]=now+target
                if now>=times[0]and replies.qsize()<2:
                    replies.put(("view",(image.tobytes(),p.text,p.time,p.applied,p.down)))
                    times[0]=now+.045
            report,secs=trial.post(text,watch,stop.is_set)
            replies.put(("turn",(trial.n,report,secs)))
        except loop.Unsupported:
            replies.put(("retry","That message was not read. Try a shorter English line with ordinary letters."))
        except loop.Stopped:
            replies.put(("retry","Stopped. The simulated button is up and the last completed turn is intact."))
        except Exception:
            replies.put(("error","The simulation stopped before the next turn. Close this window and reopen the trial."))
            return
        finally:
            text=""


class Window:
    def __init__(self,root,home,autostart=True):
        self.main=root
        self.home=home
        self.turns=0
        self.held=None
        self.closing=False
        self.busy=True
        self.state="load"
        self.stop=threading.Event()
        self.pace=[0.]
        self.messages=queue.Queue(1)
        self.replies=queue.Queue(5)
        self.thread=None
        self.letter=None
        self.timer=None
        root.title(FORMAT)
        root.configure(bg=PAPER)
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.bind("<Escape>",lambda e:self.halt())
        self.small=root.winfo_screenwidth()<1090 or root.winfo_screenheight()<790
        box=tk.Frame(root,bg=PAPER)
        box.pack(fill="both",expand=True)
        box.columnconfigure(0,weight=1)
        box.rowconfigure(1,weight=1)
        page=self.page=tk.Frame(box,bg=PAPER)
        page.grid(row=1,column=0,sticky="nsew",padx=16,pady=10)
        page.columnconfigure(1,weight=1)
        page.rowconfigure(1,weight=1)

        def label(parent,txt,font=REG,bg=None,fg=INK,**kw):
            return tk.Label(parent,text=txt,font=font,bg=bg or parent["bg"],fg=fg,
                            anchor="w",justify="left",bd=0,**kw)

        def button(parent,txt,cmd,bg=WHITE,fg=TEAL):
            return tk.Button(parent,text=txt,command=cmd,font=BOLD,bd=0,relief="flat",
                    bg=bg,fg=fg,activebackground=LIGHT,activeforeground=INK,
                    disabledforeground="#87a19e",cursor="hand2",padx=11,pady=7,
                    highlightbackground=bg,highlightthickness=1,highlightcolor=TEAL)

        band=tk.Frame(box,bg=NAVY)
        band.grid(row=0,column=0,sticky="ew")
        label(band,"Circuit V2.5",TITLE,fg=WHITE).pack(side="left",padx=(17,12),pady=10)
        label(band,"POCKET DESK    /    52M    /    START 1",BOLD,fg="#93e4cf").pack(side="left")
        label(band,"Local simulation   ·   No desktop control",SMALL,fg=WHITE).pack(side="right",padx=18)
        upper=tk.Frame(page,bg=PAPER)
        upper.grid(row=0,column=0,sticky="ew",pady=(0,8))
        label(upper,"View from the circuit",BOLD).pack(side="left")
        label(upper,"Blue pointer   ·   Red while pressed",SMALL,fg=MUTED).pack(side="right")
        w,h=(400,225)if self.small else(800,450)
        self.glass=tk.Canvas(page,width=w,height=h,bg=NAVY,bd=0,highlightthickness=0)
        self.glass.grid(row=1,column=0,sticky="nw")
        self.glass.create_text(w/2,h/2-12,text="Virtual keyboard",fill=WHITE,font=TITLE)
        self.glass.create_text(w/2,h/2+28,text="The keys appear when it starts to type.",fill="#b7dedc",font=REG)
        self.picture=self.glass.create_image(0,0,anchor="nw")
        bottom=tk.Frame(page,bg=PAPER)
        bottom.grid(row=2,column=0,sticky="ew",pady=(9,3))
        self.meter=label(bottom,"No presses",SMALL,fg=MUTED)
        self.meter.pack(side="left")
        self.speed=ttk.Combobox(bottom,state="readonly",values=OPTIONS,width=22,font=SMALL)
        self.speed.current(0)
        self.speed.bind("<<ComboboxSelected>>",lambda e:self.rate())
        self.speed.pack(side="right")

        panel=tk.Frame(page,bg=WHITE,padx=14,pady=12)
        panel.grid(row=0,column=1,rowspan=3,sticky="nsew",padx=(14,0))
        panel.columnconfigure(0,weight=1)
        panel.rowconfigure(3,weight=1)
        panel.rowconfigure(1,weight=1 if not self.small else 0)
        label(panel,"OWNER MESSAGE",BOLD,fg=TEAL).grid(row=0,column=0,sticky="ew")
        def output(row,height,style):
            field=tk.Text(panel,wrap="word",font=style,height=height,width=35,bd=0,relief="flat",
                          fg=INK,bg=WHITE,cursor="arrow",exportselection=False,
                          highlightthickness=0,spacing2=2,undo=False,takefocus=False,state="disabled")
            field.grid(row=row,column=0,sticky="nsew",pady=(5,10))
            scroll=ttk.Scrollbar(panel,orient="vertical",command=field.yview)
            field.configure(yscrollcommand=scroll.set)
            scroll.grid(row=row,column=1,sticky="ns",pady=(5,10))
            self.noclip(field)
            return field
        self.heard=output(1,3 if self.small else 5,REG)
        self.replace(self.heard,EMPTY)
        label(panel,"ACTUALLY TYPED",BOLD,fg=TEAL).grid(row=2,column=0,sticky="ew")
        self.typed=output(3,5 if self.small else 9,BODY)
        self.receipt=label(panel,"Waiting for a visit",SMALL,fg=MUTED,wraplength=290)
        self.receipt.grid(row=4,column=0,columnspan=2,sticky="ew")

        control=tk.Frame(box,bg=WHITE,padx=16,pady=9)
        control.grid(row=2,column=0,sticky="ew")
        control.columnconfigure(0,weight=1)
        self.status=label(control,"Loading and checking the 52M circuit…",BOLD,fg=TEAL,
                          wraplength=730 if self.small else 1050)
        self.status.grid(row=0,column=0,columnspan=2,sticky="ew",pady=(0,5))
        self.edit=tk.Text(control,height=3 if self.small else 2,width=36,
                          fg=INK,bg=PAPER,insertbackground=INK,wrap="word",font=REG,undo=False,
                          padx=9,pady=6,exportselection=False,bd=0,highlightthickness=1,
                          highlightbackground="#c4d3d4",highlightcolor=TEAL)
        self.edit.grid(row=1,column=0,sticky="nsew")
        self.noclip(self.edit)
        self.edit.bind("<Return>",self.submit)
        self.edit.bind("<Tab>",lambda e:self.move())
        self.post=button(control,"Send to sim",self.submit,TEAL,WHITE)
        self.post.grid(row=1,column=1,sticky="nsew",padx=(9,0))
        self.brake=button(control,"Stop  Esc",self.halt,RUST,WHITE)
        self.brake.grid(row=1,column=2,sticky="nsew",padx=(6,0))
        row=tk.Frame(control,bg=WHITE)
        row.grid(row=2,column=0,columnspan=3,sticky="ew",pady=(9,0))
        self.example=ttk.Combobox(row,state="readonly",values=NAMES,width=25,font=SMALL)
        self.example.current(0)
        self.example.pack(side="left")
        self.fill=button(row,"Insert",self.insert,LIGHT)
        self.fill.pack(side="left",padx=6)
        self.fresh=button(row,"New visit",lambda:self.operation("new"))
        self.fresh.pack(side="right")
        self.restore=button(row,"Return",lambda:self.operation("recall"))
        self.restore.pack(side="right",padx=6)
        self.keep=button(row,"Hold here",lambda:self.operation("keep"))
        self.keep.pack(side="right")
        label(control,"Synthetic text only   ·   Up to 52 words and 256 characters   ·   This trial forgets the visit on exit.",
              SMALL,fg=MUTED).grid(row=3,column=0,columnspan=3,sticky="w",pady=(4,0))
        self.controls()
        if autostart:self.start()

    @staticmethod
    def noclip(w):
        for action in ("<<Paste>>","<<Cut>>","<<Copy>>","<<PasteSelection>>","<Button-2>","<ButtonRelease-2>"):
            w.bind(action,lambda e:"break")

    def start(self):
        self.thread=threading.Thread(target=owner_input,daemon=True,
                          args=(self.home,self.messages,self.replies,self.stop,self.pace))
        self.thread.start()
        self.timer=self.main.after(25,self.poll)

    def controls(self):
        def enable(w,b):w.configure(state="normal"if b else"disabled")
        free=not self.busy
        for w in (self.post,self.fill,self.edit,self.fresh):enable(w,free)
        enable(self.restore,free and self.held is not None)
        enable(self.keep,free and self.turns>0)
        enable(self.brake,self.state=="post")
        self.example.configure(state="readonly"if free else"disabled")

    def rate(self):
        self.pace[0]=(0.,.020,1./15)[self.speed.current()]

    def move(self):
        self.post.focus_set()
        return "break"

    def replace(self,widget,s):
        widget.configure(state="normal")
        widget.delete("1.0","end")
        widget.insert("1.0",s)
        widget.configure(state="disabled")
        widget.see("end")

    def info(self,line,bad=False):
        self.status.configure(text=line,fg=CAUTION if bad else TEAL)

    def insert(self):
        if self.busy:return
        n=self.example.current()
        if n<0:return
        self.edit.delete("1.0","end")
        self.edit.insert("1.0",SAMPLE[n])
        self.edit.focus_set()
        self.info("Edit the example or press Enter to send it to the simulator.")

    def submit(self,event=None):
        if not self.busy:
            text=self.edit.get("1.0","end-1c").strip()
            if not 0<len(text)<=256 or not text.isascii()or not text.isprintable():
                self.info("Use a single English line, up to 256 printable characters.",True)
            else:
                self.replace(self.heard,text)
                self.replace(self.typed,"")
                self.receipt.configure(text="Waiting for actual simulated presses")
                self.operation("post",text)
        return "break"

    def operation(self,op,text=""):
        if self.busy:return
        self.stop.clear()
        self.busy=True
        self.state=op
        self.controls()
        self.info("Reading the simulated screen…"if op=="post"else"Updating the visit…")
        self.messages.put_nowait((op,text))

    def halt(self):
        if self.state=="post":
            self.stop.set()
            self.info("Stopping this virtual turn…",True)

    def view(self,payload):
        rgb,field,t,clicks,down=payload
        photo=tk.PhotoImage(master=self.main,data=b"P6\n800 450\n255\n"+rgb,format="PPM")
        self.letter=photo.subsample(2,2)if self.small else photo
        self.glass.itemconfigure(self.picture,image=self.letter)
        self.replace(self.typed,field)
        self.meter.configure(text=f"Tick {t:,}    ·    {clicks} clicks    ·    "+("Down"if down else"Up"))

    def reset_view(self):
        self.glass.itemconfigure(self.picture,image="")
        self.letter=None
        self.replace(self.heard,EMPTY)
        self.replace(self.typed,"")
        self.receipt.configure(text=f"After {self.turns} completed turns"if self.turns else"Waiting for a visit")
        self.meter.configure(text="Simulated button up")

    def receive(self,kind,payload):
        if kind=="view":
            self.view(payload)
            return
        if kind=="error":
            self.info(payload,True)
            self.state="error"
            self.busy=True
            self.controls()
            return
        self.state="ready"
        self.busy=False
        self.controls()
        if kind=="ready":
            self.info(WAIT)
        elif kind=="turn":
            self.turns,r,secs=payload
            done=bool(r["submit"])
            quiet=not done and not r["text"]and not r["issue"]and r["voice"]
            status="Submitted"if done else"Stayed silent"if quiet else"Unfinished"
            self.replace(self.typed,r["send"]if done else r["text"])
            self.receipt.configure(text=f"{status}   ·   {r['typed']} letters   ·   {secs:.1f} seconds")
            self.meter.configure(text=f"{r['ticks']:,} ticks    ·    {r['applied']} clicks    ·    Up")
            note=f"Turn {self.turns}   ·   {status}"
            if r["bad"]:note+=f"   ·   {r['bad']} unsupported proposals filtered"
            if r["issue"]:note+="   ·   The circuit interrupted its reply"
            self.info(note,bool(r["issue"]or r["bad"]or not(done or quiet)))
            self.edit.delete("1.0","end")
            index=self.example.current()
            if index in (0,1,2,3)and r["heard"]==SAMPLE[index]:
                self.example.current({0:1,1:3,2:3,3:5}[index])
        elif kind=="cleared":
            self.turns=0
            self.held=None
            self.reset_view()
            self.edit.delete("1.0","end")
            self.example.current(0)
            self.info("New visit. "+WAIT)
        elif kind=="kept":
            self.held=payload
            self.info(f"Held after turn {payload} in memory. Return restores this point until you start a new visit or close.")
        elif kind=="back":
            self.turns=payload
            self.reset_view()
            self.edit.delete("1.0","end")
            self.info(f"Back at turn {payload}. Send another request to try a different continuation.")
        elif kind=="retry":
            self.reset_view()
            self.info(payload,True)
        self.controls()
        self.edit.focus_set()

    def poll(self):
        self.timer=None
        if self.closing:return
        while not self.replies.empty():self.receive(*self.replies.get_nowait())
        self.timer=self.main.after(24,self.poll)

    def close(self):
        self.stop.set()
        self.closing=True
        if self.timer:self.main.after_cancel(self.timer)
        try:self.messages.put_nowait(("close",""))
        except queue.Full:pass
        self.main.withdraw()
        self.main.destroy()


def main(h):
    assert sys.flags.isolated and not sys.flags.optimize
    root=tk.Tk()
    view=Window(root,h)
    root.mainloop()
    if view.thread:view.thread.join(timeout=1.5)


if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("Expected the local data directory.")
    main(Path(sys.argv[1]))
