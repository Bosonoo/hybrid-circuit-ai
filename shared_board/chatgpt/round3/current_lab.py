"""Current Lab. Camera, phase controls and observers for one frozen electrical model."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox
from concurrent.futures import ThreadPoolExecutor

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from current_board import (Board,paint,point,icon,disk,inkpad,IDLE,WHITE,MINT,AQUA,
    GOLD,ROSE,DEEP,STREET,HUSH,TYPE,UI,ALPHA,CORNER,INK,OCC,WAIT,ARRIVE,BOUND,PATTERN,VOLT)
from studio_scene import interact,standard,strokes,export
from way_cell import Journey,TAGS

PANEL="#112737"
MID="#1B394C"
HOVER="#285269"
NOTE="Click a symbol to add a teaching dot, or run the example."
PROMPTS=("This is a dax.","This is a wug.","Point to dax.","Draw dax.")


def row(parent,color=PANEL,**kw):
    return tk.Frame(parent,bg=color,**kw)


def label(parent,title,color=WHITE,size=14,bold=False,font=UI,**kw):
    return tk.Label(parent,text=title,fg=color,bg=parent["bg"],
                    font=(font,-size,"bold" if bold else "normal"),**kw)


def sheet(panel,**kw):
    return tk.Canvas(panel,highlightthickness=0,bd=0,**kw)


class Lab:
    title="Current Lab"
    prompts=PROMPTS
    example_messages=PROMPTS
    travel=2

    def __init__(self,root,model,seed=241769,page=0):
        self.root,self.net=root,model
        self.seed,self.page=seed,page
        self.world=Board(seed,page)
        self.work=ThreadPoolExecutor(max_workers=1)
        self.future=self.timer=None
        self.testing=False
        self.dirty=False
        self.editing=False
        self.playing=False
        self.demo=False
        self.stage=0
        self.responded=None
        self.history=[]
        self.tip=[]
        self.trace=[]
        self.moves=[]
        self.sources=None
        self.read=tk.StringVar(value="Ready to learn")
        self.note=tk.StringVar(value=NOTE)
        self.live=tk.StringVar()
        self.ticks=tk.StringVar()
        self.selection=tk.StringVar()
        self.buttons={}
        self.speed=tk.IntVar(value=1)
        self.pick=None
        self.err=0.
        self.best=0.
        self.closed=False
        root.configure(bg=DEEP)
        root.title(self.title+"   /   Hybrid Circuit")
        root.minsize(965,650)
        w,h=min(1260,round(root.winfo_screenwidth()*.94)),min(820,round(root.winfo_screenheight()*.91))
        root.geometry(f"{w}x{h}")
        root.protocol("WM_DELETE_WINDOW",self.close)
        head=row(root)
        head.pack(fill="x")
        logo=sheet(head,width=46,height=60,bg=PANEL)
        logo.pack(side="left",padx=(13,2))
        logo.create_line(7,34,17,34,24,17,30,41,35,29,42,29,width=2,fill=MINT)
        disk(logo,7,34,3,MINT)
        disk(logo,42,29,3,GOLD)
        label(head,self.title,WHITE,23,True).pack(side="left")
        label(head,"  /   "+model.tag+"   ·   LOCAL",HUSH,12,True).pack(side="left",padx=6)
        for key,title,fn in (("demo","Run example",self.example),("new","New",self.reset),
                ("load","Resume",self.resume),("save","Save",self.save)):
            self.btn(head,key,title,fn,key=="demo").pack(side="right",padx=(4,15 if key=="demo" else 2))
        foot=row(root,DEEP)
        foot.pack(fill="x",side="bottom")
        label(foot,"",HUSH,13,textvariable=self.note,anchor="w").pack(fill="x",padx=18,pady=7)
        body=row(root,DEEP)
        body.pack(fill="both",expand=True,padx=14,pady=(13,0))
        body.rowconfigure(0,weight=1)
        for i,n in enumerate((22,53,25)):
            body.columnconfigure(i,weight=n,uniform="columns")
        box=row(body)
        box.grid(row=0,column=0,sticky="nsew")
        panel=row(body,PANEL)
        panel.grid(row=0,column=1,sticky="nsew",padx=11)
        info=row(body)
        info.grid(row=0,column=2,sticky="nsew")
        label(box,"01   Teach",WHITE,18,True).pack(anchor="w",padx=14,pady=(13,5))
        label(box,"Pick a picture, then name it.",HUSH,13).pack(anchor="w",padx=14)
        cards=row(box)
        cards.pack(fill="x",padx=10,pady=10)
        self.cards=[]
        for i in (0,1):
            c=sheet(cards,width=69,height=78,bg=DEEP,cursor="hand2")
            c.pack(side="left",expand=True,fill="x",padx=3)
            c.bind("<Button-1>",lambda e,j=i:self.select(self.world.slot[j]))
            c.bind("<Configure>",lambda e:self.cards_draw())
            self.cards.append(c)
        label(box,"",GOLD,12,True,textvariable=self.selection).pack(anchor="w",padx=14)
        label(box,"Try a message",HUSH,13).pack(anchor="w",padx=14,pady=(12,4))
        for i,title in enumerate(self.prompts):
            self.btn(box,"text"+str(i),title,lambda t=title:self.insert(t),left=True).pack(
                fill="x",padx=12,pady=2)
        self.log=tk.Text(box,height=2,width=10,relief="flat",padx=10,pady=8,
                 bg=DEEP,fg=WHITE,wrap="word",font=(UI,-14),state="disabled")
        self.log.pack(fill="both",expand=True,padx=12,pady=(11,7))
        self.log.tag_configure("self",foreground=HUSH)
        self.log.tag_configure("reply",foreground=MINT)
        entry=row(box)
        entry.pack(fill="x",padx=12,pady=(0,9))
        self.entry=tk.Entry(entry,font=(UI,-14),width=5,bg=WHITE,fg=DEEP,
                            insertbackground=DEEP,relief="flat")
        self.entry.pack(fill="x",ipady=6,pady=(0,6))
        self.entry.bind("<Return>",lambda e:self.send())
        self.btn(entry,"send","Send",self.send,True).pack(fill="x")
        top=row(panel)
        top.pack(fill="x",padx=13,pady=(11,7))
        label(top,"02   Follow the current",WHITE,18,True).pack(side="left")
        label(top,"",MINT,13,True,textvariable=self.ticks).pack(side="right")
        ctrl=row(panel)
        ctrl.pack(side="bottom",fill="x",padx=10,pady=(0,11))
        for key,title,fn in (("go","Run",self.toggle),("one","Step",self.one),
                 ("flip","Flip gates",lambda:self.scene("gate")),
                 ("swap","Trade pictures",lambda:self.scene("trade"))):
            self.btn(ctrl,key,title,fn,key=="go").pack(side="left",padx=2,fill="x",expand=True)
        strip=row(panel)
        strip.pack(side="bottom",fill="x",padx=10,pady=6)
        self.btn(strip,"black","Hide",lambda:self.scene("black")).pack(side="left",padx=2)
        self.btn(strip,"wall","Edit paths",self.wall_mode).pack(side="left",padx=2)
        self.btn(strip,"undo","Reset paths",lambda:self.scene("reset")).pack(side="left",padx=2)
        self.btn(strip,"speed","1×",self.rate).pack(side="right",padx=2)
        self.pad=sheet(panel,width=40,height=40,bg=DEEP,cursor="crosshair")
        self.pad.pack(fill="both",expand=True,padx=11)
        self.pad.bind("<Configure>",lambda e:self.render())
        self.pad.bind("<Button-1>",lambda e:self.mouse(e,False))
        self.pad.bind("<Button-3>",lambda e:self.mouse(e,True))
        self.pad.bind("<B1-Motion>",lambda e:self.mouse(e,False,True))
        self.pad.bind("<B3-Motion>",lambda e:self.mouse(e,True,True))
        label(info,"03   Read the field",WHITE,18,True).pack(anchor="w",padx=13,pady=(13,6))
        label(info,"",MINT,16,True,textvariable=self.read).pack(anchor="w",padx=13)
        self.data=label(info,"",WHITE,13,False,TYPE,textvariable=self.live,justify="left",anchor="w")
        self.data.pack(fill="x",padx=13,pady=(9,9))
        label(info,"Gold shows the cursor trail.\nBrighter roads have more voltage.\nCoral bars show closed gates.",
              HUSH,12,justify="left").pack(anchor="w",padx=13)
        row(info,STREET,height=1).pack(fill="x",padx=12,pady=12)
        label(info,"Drawing from memory",WHITE,16,True).pack(anchor="w",padx=13,pady=(0,7))
        self.paper=sheet(info,width=50,height=40,bg=DEEP)
        self.paper.pack(fill="both",expand=True,padx=12)
        self.paper.bind("<Configure>",lambda e:inkpad(self.paper,self.tip))
        self.btn(info,"export","Export drawing",self.export).pack(fill="x",padx=12,pady=10)
        self.render()
        self.insert(PROMPTS[0])

    def btn(self,parent,k,title,fn,primary=False,left=False):
        button=tk.Button(parent,text=title,bg=MINT if primary else MID,fg=DEEP if primary else WHITE,
                relief="flat",bd=0,activebackground=AQUA if primary else HOVER,
                activeforeground=DEEP if primary else WHITE,highlightthickness=0,
                font=(UI,-13,"bold" if primary else "normal"),padx=9,pady=5,anchor="w" if left else "center",
                cursor="hand2",command=fn)
        self.buttons[k]=button
        return button

    def insert(self,text):
        if self.future:
            return
        self.entry.delete(0,"end")
        self.entry.insert(0,text)
        self.entry.focus_set()
        self.entry.icursor("end")

    def write(self,text,source):
        self.log.configure(state="normal")
        self.log.insert("end",text+"\n",source)
        self.log.see("end")
        self.log.configure(state="disabled")

    def cards_draw(self):
        if not hasattr(self,"buttons") or len(self.cards)<2:
            return
        for i,c in enumerate(self.cards):
            c.delete("all")
            x,y=c.winfo_width()/2,c.winfo_height()/2
            icon(c,self.world.bits[i],x,y,min(y*1.65,x*1.55),WHITE)
            if not self.world.black and self.world.focus==self.world.slot[i]:
                disk(c,c.winfo_width()-10,10,5,ROSE)

    @property
    def location(self):
        return tuple(self.net.position[0].tolist())

    @property
    def charged(self):
        return bool(self.net.state[PATTERN].amax()>.5)

    def render(self):
        if not hasattr(self,"pad") or self.closed or self.future:
            return
        self.cards_draw()
        v=self.net.state[VOLT][0,:,:,0].numpy()
        x,y=self.location
        paint(self.pad,self.world,(x,y),v,self.trace)
        self.ticks.set(f"{len(self.moves):03d} ticks")
        amount=int((self.net.state[INK][0,:,OCC]>.5).sum())
        self.selection.set(f"{amount} / 6 names   ·   "+("hidden" if self.world.black else
                         "dot on" if self.world.focus is not None else "no dot"))
        self.live.set(f"Position      {x:>3}  {y:>3}\n"
                      f"Voltage       {v[y,x]:.6f}\n"
                      f"Best input    {self.best:.6f}\n"
                      f"Error bound   {self.err:.6f}\n"
                      f"Moves         {max(0,len(self.trace)-1):>5d}")

    def stop(self):
        self.playing=False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None
        self.buttons["go"].configure(text="Run")

    def select(self,k):
        if self.future:
            return
        self.demo=False
        self.world.black=False
        self.world.focus=k
        self.sources=None
        self.buttons["black"].configure(text="Hide")
        self.note.set("The dot only points. Enter a name or ask what this is.")
        self.render()

    def mouse(self,e,erase=False,drag=False):
        if self.future:
            return
        x,y=point(self.pad,e)
        if self.editing:
            if self.world.wall(x,y,not erase,self.location):
                self.sources=None
                self.render()
        elif not drag:
            hit=min(CORNER,key=lambda j:(j%3*16+8-x)**2+(j//3*16+8-y)**2)
            if (hit%3*16+8-x)**2+(hit//3*16+8-y)**2<=16:
                self.select(hit)
            else:
                self.select(None)

    def wall_mode(self):
        if self.future:
            return
        self.editing=not self.editing
        self.buttons["wall"].configure(text="Done editing" if self.editing else "Edit paths")
        self.note.set("Left drag closes a path. Right drag opens it. The cursor cell stays open."
                      if self.editing else NOTE)

    def scene(self,key):
        if self.future:
            return
        w=self.world
        if key in ("gate","reset"):
            old=w.index
            edits=w.overrides.copy()
            if key=="reset":
                w.overrides.clear()
            w.gates(0 if key=="reset" else None)
            x,y=self.location
            if w.grid[y,x] and self.charged:
                w.overrides=edits
                w.gates(old)
                self.note.set("The cursor is on that gate. Try after it moves.")
                return
        elif key=="trade":
            w.trade()
        elif key=="black":
            w.black=not w.black
            w.focus=None
            self.buttons["black"].configure(text="Show" if w.black else "Hide")
        self.sources=None
        self.note.set("Sensor changed. Stored voltages have been left intact.")
        self.render()

    def rate(self):
        s={1:3,3:8,8:1}[self.speed.get()]
        self.speed.set(s)
        self.buttons["speed"].configure(text=f"{s}×")

    def send(self,planned=False):
        if self.future or self.closed:
            return
        try:
            text=standard(self.entry.get().strip())
        except ValueError as exc:
            self.note.set(str(exc))
            return
        self.stop()
        if not planned:
            self.demo=False
        self.write("You   "+text,"self")
        self.insert("")
        self.responded=None
        self.sources=None
        self.dirty=True
        self.read.set("Listening")
        self.note.set("The same state is processing the message.")
        self.future=self.work.submit(interact,self.net,text,self.world.photo())
        self.root.after(12,self.check)

    def check(self):
        if self.closed:
            return
        if not self.future.done():
            self.root.after(10,self.check)
            return
        future,self.future=self.future,None
        try:
            q=future.result()
        except Exception as exc:
            self.demo=False
            self.note.set("The message could not be evaluated. Try New.")
            self.read.set("Stopped")
            if self.testing:
                raise
            return
        self.responded=q
        if self.testing:
            self.history.append(q)
        self.write("Circuit   "+(q["answer"] or "(quiet)"),"reply")
        self.world.focus=None
        self.read.set("Listening complete")
        if q["drawing"]:
            self.tip=q["trace"]
            inkpad(self.paper,self.tip)
            self.read.set("Pen at rest" if not q["active"] else "Stroke limit")
            self.note.set("Actual pen contacts on the blank page. Use Export drawing for an SVG.")
        elif q["writing"]:
            self.note.set("A picture contact changed. Send another name or point request.")
        elif q["cap"]:
            self.note.set("The speaker reached its character limit.")
        else:
            self.note.set("Use the controls to change the scene.")
        if self.charged:
            self.trace=[self.location]
            self.moves=[]
            self.best=self.err=0.
            self.read.set("Request active")
            self.note.set("Watch the voltages. Move a gate while the cursor travels.")
            self.render()
            self.start()
            return
        self.render()
        if self.demo:
            if self.stage<self.travel:
                self.stage+=1
                self.later(self.example_turn,480)
            elif self.stage==self.travel:
                self.demo=False
                self.note.set("No destination activated. The example stopped.")
            else:
                self.demo=False
                self.note.set("The example is complete. Try a different request or change the board.")

    def later(self,fn,ms=32):
        def go():
            self.timer=None
            if not self.closed:
                fn()
        self.timer=self.root.after(1 if self.testing else ms,go)

    def start(self):
        if self.future or self.playing:
            return
        if not self.charged:
            self.note.set("Name a symbol and ask the circuit to point to it first.")
            return
        self.playing=True
        self.buttons["go"].configure(text="Pause")
        self.later(self.beat)

    def toggle(self):
        if self.future:
            return
        if self.playing:
            self.stop()
            self.read.set("Paused")
        else:
            self.start()

    def one(self):
        if self.future:
            return
        self.stop()
        if self.charged:
            self.beat()
        else:
            self.note.set("Use a pointing request to charge the field.")

    def beat(self):
        count=self.speed.get() if self.playing else 1
        for _ in range(count):
            if self.sources is None:
                self.sources=self.net.project(self.world.photo(),self.world.rgb)
            a,(best,residue)=self.net.tick(self.sources)
            k=int(a[0])
            self.best=float(best[0])
            self.err=getattr(self.net.model,"error_scale",BOUND)*float(residue[0])
            self.moves.append(ALPHA[k])
            self.dirty=True
            if k==ARRIVE:
                self.stop()
                self.read.set("Stopped at source")
                self.note.set("The model issued its own stop. The orange line shows its actual route.")
                if self.demo and self.stage==self.travel:
                    self.stage+=1
                    self.later(self.example_turn,850)
                else:
                    self.demo=False
                break
            if k<4:
                self.trace.append(self.location)
                self.read.set("Moving")
                x,y=self.location
                if self.world.grid[y,x]:
                    self.stop()
                    self.demo=False
                    self.read.set("Collision")
                    self.note.set("The simulated cursor hit a wall. Use New for a fresh attempt.")
                    break
                if self.demo and self.stage==self.travel and len(self.trace)==21:
                    self.scene("gate")
                    self.note.set("The example has closed the short route. Watch for the reversal.")
            else:
                self.read.set("Waiting for a signal")
            if len(self.moves)%256==0:
                self.stop()
                self.demo=False
                self.read.set("Paused after 256")
                self.note.set("No stop so far. Try opening a path or restoring a sign, then press Run.")
                break
        if self.playing:
            self.later(self.beat)
        self.render()

    def example(self):
        if self.future:
            return
        if not self.reset():
            return
        self.demo=True
        self.stage=0
        self.example_turn()

    def example_turn(self):
        if not self.demo:
            return
        self.world.focus=self.world.slot[self.stage] if self.stage<2 else None
        self.world.black=self.stage==self.travel+1
        self.buttons["black"].configure(text="Show" if self.world.black else "Hide")
        self.render()
        self.insert(self.example_messages[self.stage])
        self.send(True)

    def replace(self):
        if self.future:
            return False
        self.stop()
        if self.dirty and not self.testing:
            if not messagebox.askyesno("Replace active state",
                  "Replace your current unsaved state? Previous saves will remain."):
                return False
        self.demo=False
        return True

    def refresh(self):
        self.responded=None
        self.history=[]
        self.sources=None
        self.err=self.best=0.
        self.moves=[]
        self.tip=[]
        self.trace=[self.location]
        self.dirty=False
        if self.editing:
            self.wall_mode()
        self.buttons["black"].configure(text="Show" if self.world.black else "Hide")
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.configure(state="disabled")
        self.render()
        inkpad(self.paper,self.tip)

    def reset(self):
        if not self.replace():
            return False
        self.net.begin()
        self.world=Board(self.seed,self.page)
        self.refresh()
        self.insert(PROMPTS[0])
        self.read.set("Ready to learn")
        self.note.set(NOTE)
        return True

    def save(self):
        if self.future:
            return
        self.stop()
        self.demo=False
        try:
            self.net.save()
            self.dirty=False
            self.note.set("Saved the circuit locally. Unencrypted. Paths, messages and the page are not saved.")
        except (OSError,ValueError):
            self.note.set("Unable to write to the private folder.")

    def resume(self):
        if not self.replace():
            return
        try:
            self.net.latest()
        except (OSError,ValueError):
            self.note.set("No compatible saved circuit was found.")
            return
        self.world.focus=None
        self.refresh()
        self.insert("")
        self.read.set("Paused" if self.charged else "Loaded")
        self.note.set("Circuit restored with the current camera. Press Run for a pending request.")

    def export(self):
        try:
            path=export(self.tip)
        except (OSError,ValueError):
            self.note.set("Draw a picture first and check the private folder.")
            return
        self.note.set("Saved in the private studio-art folder as "+path.name)

    def close(self):
        self.stop()
        if self.dirty and not self.testing and not messagebox.askyesno(
             "Close "+self.title,"Close without saving your current circuit state?"):
            return
        self.closed=True
        self.work.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=TAGS,default="C1")
    cli.add_argument("--page",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--test",action="store_true")
    version=cli.add_mutually_exclusive_group()
    version.add_argument("--local-bound",action="store_true",help="use the default local bounds")
    version.add_argument("--original",action="store_true",help="use the older global bounds and saves")
    args=cli.parse_args()
    torch.set_num_threads(1)
    try:
        if not args.original:
            from quiet_cell import LocalTrip
            net=LocalTrip(args.model)
        else:
            net=Journey(args.model)
    except (OSError,ValueError,AssertionError):
        sys.exit("Missing or changed private weights. Please see CURRENT.md.")
    root=tk.Tk()
    if args.test:
        root.withdraw()
    ui=Lab(root,net,page=args.page-1)
    if args.test:
        from current_test import buttons
        ui.testing=True
        try:
            rec=buttons(ui)
            print(args.model,rec["result"])
        finally:
            ui.close()
    else:
        root.mainloop()


if __name__=="__main__":
    main()
