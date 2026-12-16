"""A local teaching surface for the measured circuit. No hidden replies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_runtime import Studio,TAGS
from studio_scene import (Screen,interact,strokes,export,SIDE,TILE,standard,INK,OCC)

NAVY="#102C37"
DARK="#0F2531"
NIGHT="#163845"
RULE="#D4DEDB"
PAPER="#F9FBF9"
BACK="#E7EEEB"
WHITE="#FFFFFF"
SEA="#026B62"
FOG="#506568"
GREEN="#A1F2C7"
ORANGE="#FFBD70"
DOT="#D04B39"
SANS="Segoe UI"

SUGGEST=("This is a dax.","This is a wug.","What is this?","Point to dax.",
         "Draw dax.","Put dax left of wug.","Put wug above dax.")
DEMO=((2,SUGGEST[0]),(4,SUGGEST[1]),(2,SUGGEST[2]),(None,SUGGEST[3]),(-1,SUGGEST[5]))


def square(surface):
    w,h=surface.winfo_width(),surface.winfo_height()
    width=max(1.,min(w,h)-20.)
    return width/SIDE,(w-width)/2,(h-width)/2


def circle(surface,x,y,r,c):
    surface.create_oval(x-r,y-r,x+r,y+r,width=0,fill=c)


def label(root,text,fg=NAVY,bg=WHITE,size=10,bold=False,**kw):
    return tk.Label(root,text=text,bg=bg,fg=fg,font=(SANS,size,"bold" if bold else "normal"),**kw)


def frame(root,bg=WHITE,**kw):
    return tk.Frame(root,bg=bg,**kw)


def shade(canvas,position,letter,x0,y0,z):
    x,y=position
    sx,sy=z*(x+.5)+x0,z*(y+.5)+y0
    circle(canvas,sx,sy,z*.99,NAVY)
    circle(canvas,sx,sy,z*.67,ORANGE if letter else GREEN)


class Window:
    def __init__(self,root,model):
        self.root,self.model=root,model
        self.photo=Screen()
        self.work=ThreadPoolExecutor(max_workers=1)
        self.future=None
        self.clock=None
        self.testing=False
        self.response=None
        self.paper=[]
        self.head=0
        self.sketch=False
        self.last=None
        self.unsaved=False
        self.demo=[]
        self.buttons={}
        self.note=tk.StringVar(value="The red dot points to a picture. Give it a name or run the example.")
        self.capacity=tk.StringVar(value="0 of 6 names")
        self.readout=tk.StringVar(value="0 movements")
        self.drive=tk.StringVar(value="")
        root.title("Circuit Studio")
        root.configure(bg=BACK)
        w,h=root.winfo_screenwidth(),root.winfo_screenheight()
        root.geometry(f"{min(1290,round(w*.94))}x{min(795,round(h*.92))}")
        root.minsize(935,610)
        root.protocol("WM_DELETE_WINDOW",self.close)
        top=frame(root,NAVY)
        top.pack(side="top",fill="x")
        logo=tk.Canvas(top,bg=NAVY,width=42,height=48,highlightthickness=0)
        logo.pack(side="left",padx=(15,2),pady=7)
        logo.create_line(7,30,16,17,31,28,fill=GREEN,width=2)
        for x,y,c in ((7,30,WHITE),(16,17,GREEN),(31,28,ORANGE)):
            circle(logo,x,y,4,c)
        label(top,"Circuit Studio",WHITE,NAVY,16,True).pack(side="left")
        label(top,f"    {model.tag}    /    LOCAL",GREEN,NAVY,9,True).pack(side="left")
        for key,title in (("reset","New"),("night","Sleep"),("load","Resume"),("save","Save")):
            self.button(top,key,title,lambda n=key:self.manage(n),"night").pack(
                    side="right",padx=(2,15 if key=="reset" else 2),pady=8)
        self.button(top,"demo","Run example",self.example,"mint").pack(side="right",padx=(4,12))
        lower=frame(root,WHITE)
        lower.pack(side="bottom",fill="x",padx=14,pady=(0,12))
        question=frame(lower,PAPER,highlightthickness=1,highlightbackground=RULE)
        question.pack(side="top",fill="x",padx=12,pady=(10,5))
        self.button(question,"send","Send",self.send,"green").pack(side="right",padx=5,pady=4,ipadx=13)
        self.entry=tk.Entry(question,bg=PAPER,fg=NAVY,insertbackground=SEA,font=(SANS,13),borderwidth=0)
        self.entry.pack(side="left",expand=True,fill="x",padx=12,pady=7)
        self.entry.bind("<Return>",lambda e:self.send())
        self.entry.bind("<Escape>",lambda e:self.insert(""))
        chips=frame(lower)
        chips.pack(side="top",fill="x",padx=12,pady=(0,7))
        label(chips,"Try",FOG,WHITE,9,True).pack(side="left",padx=(0,6))
        for i,line in enumerate(SUGGEST):
            self.button(chips,f"pick{i}",line,lambda q=line:self.insert(q),"chip").pack(side="left",padx=2)
        message=label(root,"",SEA,BACK,10,True,textvariable=self.note,anchor="w")
        message.pack(side="bottom",fill="x",padx=17,pady=(2,6))
        mid=frame(root,BACK)
        mid.pack(side="top",expand=True,fill="both",padx=14,pady=(12,3))
        for index,weight in enumerate((34,34,32)):
            mid.columnconfigure(index,weight=weight,uniform="parts")
        mid.rowconfigure(0,weight=1)
        a,b,c=frame(mid),frame(mid,DARK),frame(mid)
        for col,item in enumerate((a,b,c)):
            item.grid(row=0,column=col,padx=((0,5),(5,5),(5,0))[col],sticky="nsew")
        label(a,"Your card",size=13,bold=True,anchor="w").pack(fill="x",padx=13,pady=(11,1))
        label(a,"Click to point. A second click turns the dot off.",FOG,WHITE,9,
              anchor="w").pack(fill="x",padx=13,pady=(0,3))
        tools=frame(a)
        tools.pack(side="bottom",fill="x",padx=9,pady=(3,10))
        for key,title,fn in (("hide","Hide",self.toggle),("shuffle","Shuffle",self.shuffle),
                           ("edit","Edit",self.edit),("next","New card",self.next)):
            self.button(tools,key,title,fn).pack(side="left",padx=2,expand=True,fill="x")
        self.counter=label(a,"",SEA,WHITE,9,True,textvariable=self.capacity,anchor="w")
        self.counter.pack(side="bottom",fill="x",padx=13,pady=(1,6))
        self.view=tk.Canvas(a,bg=WHITE,width=1,height=1,highlightthickness=0,cursor="hand2")
        self.view.pack(fill="both",expand=True)
        self.view.bind("<Configure>",lambda e:self.card())
        for gesture in ("<Button-1>","<B1-Motion>","<Button-3>","<B3-Motion>"):
            self.view.bind(gesture,lambda e,g=gesture:self.point(e,"Motion" in g,"3" in g))
        label(b,"Circuit pen",WHITE,DARK,13,True,anchor="w").pack(fill="x",padx=13,pady=(11,1))
        label(b,"48 × 48    /    live movement",GREEN,DARK,9,anchor="w").pack(fill="x",padx=13,pady=(0,3))
        bar=frame(b,DARK)
        bar.pack(side="bottom",fill="x",padx=9,pady=(3,10))
        for key,title,fn in (("steps","Wave 24",self.change),("replay","Replay",self.replay),
                             ("export","Save SVG",self.output)):
            self.button(bar,key,title,fn,"night").pack(side="left",padx=2,expand=True,fill="x")
        label(b,"",GREEN,DARK,9,False,textvariable=self.readout,anchor="w").pack(
            side="bottom",fill="x",padx=13,pady=(1,6))
        self.pad=tk.Canvas(b,bg=DARK,width=1,height=1,highlightthickness=0)
        self.pad.pack(fill="both",expand=True)
        self.pad.bind("<Configure>",lambda e:self.redraw())
        label(c,"Conversation",size=13,bold=True,anchor="w").pack(fill="x",padx=13,pady=(11,1))
        label(c,"The history on this page is for you.",FOG,WHITE,9,anchor="w").pack(fill="x",padx=13)
        info=frame(c,PAPER)
        info.pack(side="bottom",fill="x",padx=10,pady=10)
        label(info,"SPEAKER INPUT",SEA,PAPER,8,True,anchor="w").pack(fill="x",padx=8,pady=(6,1))
        self.ear=label(info,"",FOG,PAPER,9,textvariable=self.drive,anchor="w",justify="left",wraplength=235)
        self.ear.pack(fill="x",padx=8,pady=(0,7))
        self.ear.bind("<Configure>",lambda e:self.ear.configure(wraplength=max(100,e.width-8)))
        self.log=tk.Text(c,bg=WHITE,fg=NAVY,wrap="word",relief="flat",font=(SANS,11),
                         height=1,width=1,spacing1=2,spacing3=3,cursor="arrow")
        self.log.pack(expand=True,fill="both",padx=13,pady=(9,2))
        for name,tint in (("You",FOG),("Circuit",SEA),("Guide",NAVY)):
            self.log.tag_configure(name,foreground=tint,font=(SANS,9,"bold"),spacing1=6)
        self.write("Guide","Name two pictures, shuffle the card and ask for one. Hide the card to draw from memory.")
        self.write("Guide","Edit lets you draw in a square. Right-drag to erase. The circuit has six picture slots.")
        self.drive.set("A name from a picture uses a fixed internal question and the learned spelling contacts.")
        self.insert(SUGGEST[0])

    def button(self,parent,key,text,fn,look="plain"):
        fg,bg={"green":(WHITE,SEA),"mint":(NAVY,GREEN),"night":(WHITE,NIGHT),
               "chip":(SEA,PAPER),"plain":(SEA,BACK)}[look]
        b=tk.Button(parent,text=text,command=fn,bg=bg,fg=fg,font=(SANS,9,"bold"),
             activebackground=ORANGE,activeforeground=NAVY,relief="flat",borderwidth=0,
             cursor="hand2",padx=7 if look!="chip" else 5,pady=5,disabledforeground="#79908F")
        self.buttons[key]=b
        return b

    def write(self,who,line):
        self.log.configure(state="normal")
        self.log.insert("end",who.upper()+"\n",who)
        self.log.insert("end",line+"\n")
        self.log.configure(state="disabled")
        self.log.see("end")

    def busy(self):
        return self.future is not None or self.clock is not None

    def ready(self,enable):
        for button in self.buttons.values():
            button.configure(state="normal" if enable else "disabled")
        self.entry.configure(state="normal" if enable else "disabled")
        if enable:
            self.entry.focus_set()

    def insert(self,text):
        if not self.busy():
            self.entry.delete(0,"end")
            self.entry.insert(0,text)
            self.entry.focus_set()
            self.entry.selection_range(0,"end")

    def card(self):
        c=self.view
        c.delete("all")
        k,a,b=square(c)
        z=k*TILE
        if not self.photo.visible:
            c.create_rectangle(a,b,a+3*z,b+3*z,fill=PAPER,outline=RULE)
            c.create_text(a+1.5*z,b+1.5*z,text="Camera blank",fill=FOG,font=(SANS,11,"bold"))
            return
        for j,block in enumerate(self.photo.patches):
            x,y=a+(j%3)*z,b+(j//3)*z
            current=j==self.photo.focus
            c.create_rectangle(x+2,y+2,x+z-2,y+z-2,fill="#FFF5F2" if current else PAPER,
                               outline=DOT if current else RULE,width=2 if current else 1)
            for index in torch.nonzero(block).flatten().tolist():
                u,v=x+(index%TILE)*k,y+(index//TILE)*k
                c.create_rectangle(u,v,u+k+.3,v+k+.3,fill=NAVY,width=0)
            if current:
                circle(c,x+2.5*k,y+2.5*k,max(3,k*.88),WHITE)
                circle(c,x+2.5*k,y+2.5*k,max(2,k*.62),DOT)
        if self.response and self.response["pointing"]:
            trace=self.response["trace"]
            if self.head:
                px,py,_=trace[min(self.head,len(trace))-1]
                shade(c,(px,py),True,a,b,k)

    def point(self,event,drag=False,erase=False):
        if self.busy() or not self.photo.visible:
            return
        k,a,b=square(self.view)
        x,y=int((event.x-a)//k),int((event.y-b)//k)
        if not 0<=x<SIDE or not 0<=y<SIDE:
            return
        j=x//TILE+3*(y//TILE)
        if not self.sketch:
            if drag or erase:
                return
            self.photo.select(j)
            self.note.set("Pointing turned off." if self.photo.focus is None else
                          "Pointing to the highlighted square. Enter a name or ask what this is.")
        else:
            if drag and self.last is not None and self.last[0]!=j:
                return
            pos=(x%TILE,y%TILE)
            pts=[self.last[1],pos] if drag and self.last and self.last[0]==j else [pos]
            self.photo.edit(j,pts,erase)
            self.last=(j,pos)
        self.response=None
        self.card()

    def camera(self):
        self.response=None
        self.sketch=False
        self.last=None
        self.buttons["hide"].configure(text="Hide" if self.photo.visible else "Show")
        self.buttons["edit"].configure(text="Edit")
        self.buttons["next"].configure(text="New card")
        self.card()

    def toggle(self):
        self.photo.visible=not self.photo.visible
        self.camera()
        self.note.set("Card visible." if self.photo.visible else
                      "Blank sensor. Try drawing two things from memory.")

    def shuffle(self):
        self.photo.shuffle()
        self.camera()
        self.note.set("Same shapes in shuffled positions. The pointer is off.")

    def next(self):
        if self.sketch:
            if self.photo.focus is not None:
                self.photo.edit(self.photo.focus,[])
                self.card()
                self.note.set("Square cleared. Draw a new picture here.")
            return
        self.photo.scene(self.photo.page+1)
        self.camera()
        self.note.set("New practice card. Earlier names stay in the circuit.")

    def edit(self):
        if self.sketch:
            self.camera()
            self.note.set("Click the picture you want to talk about.")
            return
        self.sketch=True
        self.photo.visible=True
        self.response=None
        self.buttons["edit"].configure(text="Done")
        self.buttons["next"].configure(text="Clear tile")
        self.card()
        self.note.set("Drag inside a square to draw. Right-drag to erase. Then click Done.")

    def change(self):
        s=self.model.model
        s.settle={"normal":"local","local":"brief","brief":"normal"}[s.settle]
        n={"normal":24,"local":0,"brief":4}[s.settle]
        self.buttons["steps"].configure(text=f"Wave {n}")
        self.note.set(f"Next drawing uses {n} spreading steps when the tip meets a dead end.")

    def output(self):
        try:
            path=export(self.paper)
            self.write("Guide",f"Saved {path.name} in {path.parent}.")
            self.note.set("Saved an editable SVG with one group per actual stroke.")
            self.saved_art=path
        except ValueError as exc:
            self.note.set(str(exc))
        except OSError:
            self.note.set("Could not write in the private drawing folder.")

    def redraw(self):
        c=self.pad
        c.delete("all")
        k,a,b=square(c)
        right,bottom=a+k*SIDE,b+k*SIDE
        c.create_rectangle(a,b,right,bottom,fill="#102F3C",outline="#325260")
        for j in range(4,SIDE,4):
            color="#345363" if j%TILE==0 else "#1F424E"
            c.create_line(a+k*j,b,a+k*j,bottom,fill=color)
            c.create_line(a,b+k*j,right,b+k*j,fill=color)
        if not self.paper:
            self.readout.set("Waiting for the first stroke")
            return
        values=self.paper[:self.head] if self.response and self.response["drawing"] else self.paper
        lines=strokes(values)
        count=sum(len(p) for p in lines)
        for segment in lines:
            pts=[v for x,y in segment for v in (a+(x+.5)*k,b+(y+.5)*k)]
            if len(pts)>2:
                c.create_line(*pts,width=max(1.,k*.84),fill=GREEN,capstyle="round",joinstyle="round")
            else:
                circle(c,*pts,k*.43,GREEN)
        if values:
            px,py,part=values[-1]
            shade(c,(px,py),part is not None,a,b,k)
        self.readout.set(f"{max(0,len(values)-1)} ticks     {len(lines)} strokes     {count} ink marks")

    def replay(self):
        if not self.paper:
            self.note.set("There is no drawing to replay.")
            return
        self.ready(False)
        self.response=dict(drawing=True,pointing=False,trace=self.paper,cap=False,active=False)
        self.note.set("Replaying the recorded local movements.")
        self.head=0
        self.advance()

    def advance(self):
        self.clock=None
        self.head+=1
        q=self.response
        if q["drawing"]:
            self.redraw()
        elif q["pointing"]:
            self.card()
        if self.head<len(q["trace"]):
            self.clock=self.root.after(1 if self.testing else 14,self.advance)
            return
        msg="Pen stopped." if q["drawing"] else "Pointer stopped."
        if q["active"]:
            msg="Movement hit the step limit."
        if q["cap"]:
            msg="The speaker reached its character limit."
        self.finish(msg)

    def finish(self,text):
        self.note.set(text)
        if self.demo:
            self.clock=self.root.after(1 if self.testing else 440,self.example_step)
        else:
            self.ready(True)

    def send(self):
        if self.busy():
            return
        try:
            text=standard(self.entry.get())
        except ValueError as exc:
            self.note.set(str(exc))
            return
        if self.sketch:
            self.camera()
        self.insert("")
        self.ready(False)
        self.write("You",text)
        self.note.set("The circuit is responding…")
        self.future=self.work.submit(interact,self.model,text,self.photo.photo())
        self.unsaved=True
        self.check()

    def check(self):
        self.clock=None
        if not self.future.done():
            self.clock=self.root.after(12,self.check)
            return
        future=self.future
        self.future=None
        try:
            q=future.result()
        except Exception as exc:
            self.demo.clear()
            self.ready(True)
            self.note.set("The circuit could not complete the turn. Start a new state or resume a save.")
            if self.testing:
                raise
            print(type(exc).__name__,"during response",file=sys.stderr)
            return
        self.response=q
        self.head=0
        self.drive.set(q["input"])
        self.capacity.set(f"{q['marks']} of 6 picture contacts occupied")
        self.write("Circuit",q["answer"] or "(no reply)")
        self.card()
        if q["drawing"]:
            self.paper=q["trace"]
            self.note.set("Replaying movements from the circuit.")
            self.advance()
        elif q["pointing"]:
            self.note.set("The amber pointer shows the circuit's movement.")
            self.advance()
        else:
            self.finish("The speaker reached its limit." if q["cap"] else
                        "A picture contact changed." if q["writing"] else
                        "No movement. Any earlier drawing stays on the page.")

    def example(self):
        if self.busy():
            return
        if self.unsaved and not self.testing:
            if not messagebox.askyesno("New example","Start an empty state? Unsaved teaching will be lost."):
                return
        self.manage("reset",ask=False)
        self.demo=list(DEMO)
        self.example_step()

    def example_step(self):
        self.clock=None
        self.ready(True)
        loc,text=self.demo.pop(0)
        self.photo.visible=loc!=-1
        self.photo.focus=loc if self.photo.visible else None
        self.camera()
        self.insert(text)
        self.send()

    def manage(self,action,ask=True):
        if self.busy():
            return
        if ask and not self.testing and action!="save":
            if action=="night":
                if not messagebox.askyesno("Sleep experiment",
                        "Only personal name weights survive sleep. This clears the live pictures, lamp, focus and page. Continue?"):
                    return
            elif self.unsaved and not messagebox.askyesno("Replace state",
                           "Replace the current state? Changes since the last save will be lost."):
                return
        try:
            if action=="save":
                self.model.save()
                self.unsaved=False
                self.note.set("Saved locally. The unencrypted state can contain names and pictures.")
                return
            if action=="load":
                self.model.latest()
                text="Resumed the latest state. Camera blank. Ask for a picture or a name."
            elif action=="night":
                self.model.night()
                text="Only the small personal name weights remain. Ask about someone you introduced."
            else:
                self.model.clear()
                text="New state. Earlier saves are unchanged."
        except (OSError,ValueError) as exc:
            self.note.set(str(exc) if isinstance(exc,ValueError) else "The private folder could not be opened.")
            return
        self.unsaved=action=="night"
        self.demo=[]
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.configure(state="disabled")
        self.write("Guide",text)
        self.note.set(text)
        self.paper=[]
        self.head=0
        self.insert("")
        self.drive.set("")
        self.photo=Screen()
        self.photo.visible=action=="reset"
        self.camera()
        self.redraw()
        amount=int((self.model.state[INK][0,:,OCC]>.5).sum())
        self.capacity.set(f"{amount} of 6 picture contacts occupied")

    def close(self):
        if self.clock is not None:
            self.root.after_cancel(self.clock)
        self.work.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=TAGS,default="C1")
    cli.add_argument("--test",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1)
    try:
        model=Studio(args.model)
    except (ValueError,OSError,AssertionError):
        sys.exit("The private model files are missing or have changed. See the Circuit Studio guide.")
    root=tk.Tk()
    if args.test:
        root.withdraw()
    ui=Window(root,model)
    if args.test:
        from studio_test import controls
        try:
            controls(ui)
        finally:
            ui.close()
    else:
        root.mainloop()


if __name__=="__main__":
    main()
