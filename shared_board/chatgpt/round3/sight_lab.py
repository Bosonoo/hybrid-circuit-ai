"""R3VIEW. A local experiment with visible pointing, speaking and drawing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sight import Cards,Board,SIDE,STEPS,STOP,TOUCH,SAMPLES,positions,send,points
from memory_session import standard,TAGS

DEEP="#102832"
BLUE="#526DED"
INK="#18363B"
MUTED="#4D686E"
MINT="#74E3BF"
SEA="#096961"
RED="#CD4036"
SOFT="#ECF1ED"
WHITE="#FFFFFF"
RULE="#D0DCD7"
SUN="#FFC571"


def geometry(canvas,pad=8):
    w=max(canvas.winfo_width(),10)
    h=max(canvas.winfo_height(),10)
    k=max(.05,(min(w,h)-pad*2)/SIDE)
    return k,(w-k*SIDE)*.5,(h-k*SIDE)*.5


def dot(canvas,x,y,k,color,tag=None):
    canvas.create_oval(x-k,y-k,x+k,y+k,fill=color,width=0,tags=tag or "")


def line(canvas,ls,k,u,v,color):
    if not ls:
        return
    if len(ls)==1:
        x,y=ls[0]
        dot(canvas,u+(x+.5)*k,v+(y+.5)*k,max(1.5,.45*k),color)
        return
    pts=[z for x,y in ls for z in (u+(x+.5)*k,v+(y+.5)*k)]
    canvas.create_line(*pts,fill=color,width=max(2,k*.82),capstyle="round",joinstyle="round")


def card(canvas,img,selected,index):
    canvas.delete("all")
    w,h=canvas.winfo_width(),canvas.winfo_height()
    canvas.configure(bg=WHITE if img is not None else "#DFE7E4",
                     highlightbackground=RED if selected else RULE,highlightthickness=2)
    if img is None:
        canvas.create_text(w*.5,h*.5,text="Blank",fill=MUTED,font=("Segoe UI",9))
        return
    k,u,v=geometry(canvas,10)
    for y,x in img[0].gt(.5).nonzero().tolist():
        a,b=u+k*x,v+k*y
        canvas.create_rectangle(a,b,a+k+.55,b+k+.55,fill=INK,width=0)
    y,x=img[1].argmax().item()//SIDE,img[1].argmax().item()%SIDE
    dot(canvas,u+(x+.5)*k,v+(y+.5)*k,max(3,k*1.35),BLUE)
    canvas.create_text(11,9,text=str(index+1),anchor="nw",fill=MUTED,font=("Segoe UI",9,"bold"))
    if selected:
        dot(canvas,w*.5,v+(SIDE-2.5)*k,5,RED)


class Window:
    def __init__(self,root,model):
        import tkinter as tk
        self.root=root
        self.model=model
        self.tk=tk
        self.thread=ThreadPoolExecutor(max_workers=1)
        self.cards=Cards()
        self.pending=None
        self.timer=None
        self.actions={}
        self.photos=[]
        self.receipt=None
        self.strokes=[]
        self.visible=0
        self.sketch=False
        self.dots=[]
        self.pressed=False
        self.testing=False
        root.title("Circuit  /  Sight and ink")
        root.configure(bg=SOFT)
        w,h=root.winfo_screenwidth(),root.winfo_screenheight()
        root.geometry(f"{min(1150,int(.95*w))}x{min(796,int(.90*h))}")
        root.minsize(850,611)
        root.protocol("WM_DELETE_WINDOW",self.close)

        def label(parent,text,fg,bg,size=10,bold=False,**kw):
            face=("Segoe UI",size,"bold") if bold else ("Segoe UI",size)
            return tk.Label(parent,text=text,fg=fg,bg=bg,font=face,**kw)

        def button(dest,title,fn,primary=False):
            b=tk.Button(dest,text=title,bg=SEA if primary else WHITE,
                        fg=WHITE if primary else SEA,activebackground="#D9EAE2",activeforeground=DEEP,
                        font=("Segoe UI",10,"bold"),relief="flat",bd=0,padx=10,pady=5,
                        highlightthickness=0,cursor="hand2",command=fn)
            self.actions[title]=b
            return b

        top=tk.Frame(root,bg=DEEP,padx=18,pady=11)
        top.pack(fill="x")
        label(top,"Circuit",MINT,DEEP,17,True).pack(side="left")
        label(top,"  /   Sight and ink",WHITE,DEEP,13).pack(side="left")
        label(top,f"LOCAL     •     ONE STATE     /     {model.tag}",MINT,DEEP,9,True).pack(side="right")
        status=tk.Frame(root,bg=SOFT,padx=17,pady=7)
        status.pack(side="bottom",fill="x")
        self.note=tk.StringVar(value="Click a card. The red dot is your pointer. The blue dot marks the start of a stroke.")
        self.status=label(status,"",MUTED,SOFT,10,textvariable=self.note,justify="left",anchor="w")
        self.status.pack(fill="x")
        status.bind("<Configure>",lambda e:self.status.configure(wraplength=max(350,e.width-42)))
        main=tk.Frame(root,bg=SOFT)
        main.pack(fill="both",expand=True,padx=16,pady=(14,0))
        main.grid_columnconfigure(0,weight=9,uniform="side")
        main.grid_columnconfigure(1,weight=10,uniform="side")
        main.grid_rowconfigure(0,weight=1)
        chat=tk.Frame(main,bg=WHITE,highlightbackground=RULE,highlightthickness=1)
        chat.grid(row=0,column=0,sticky="nsew",padx=(0,12))
        desk=tk.Frame(main,bg=SOFT)
        desk.grid(row=0,column=1,sticky="nsew")
        bar=tk.Frame(chat,bg=WHITE,padx=4,pady=4)
        bar.pack(fill="x")
        for title,op in (("New","clear"),("Save","save"),("Resume latest","latest")):
            button(bar,title,lambda key=op:self.manage(key)).pack(side="left")
        tk.Frame(chat,bg=RULE,height=1).pack(fill="x")
        keyline=tk.Frame(chat,bg=WHITE,padx=12,pady=10)
        keyline.pack(fill="x",side="bottom")
        self.entry=tk.Entry(keyline,bg=SOFT,fg=DEEP,font=("Segoe UI",12),insertbackground=SEA,
            highlightthickness=1,highlightbackground=RULE,highlightcolor=SEA,relief="flat")
        button(keyline,"Send",self.submit,True).pack(side="right",padx=(8,0))
        self.entry.pack(fill="both",expand=True,ipady=5)
        self.entry.bind("<Return>",lambda e:self.submit())
        self.entry.focus_set()
        samples=tk.Frame(chat,bg=SOFT,padx=6,pady=7)
        samples.pack(fill="x",side="bottom")
        for i,(title,phrase) in enumerate(SAMPLES):
            button(samples,title,lambda s=phrase:self.insert(s)).grid(column=i%3,row=i//3,padx=1,pady=1,sticky="ew")
        for i in range(3):
            samples.grid_columnconfigure(i,weight=1,uniform="examples")
        label(chat,"TRY A MESSAGE    /    EDIT BEFORE SENDING",MUTED,SOFT,9,True,
              anchor="w",padx=10,pady=3).pack(fill="x",side="bottom")
        scroll=tk.Scrollbar(chat)
        scroll.pack(side="right",fill="y")
        self.log=tk.Text(chat,state="disabled",wrap="word",font=("Segoe UI",11),bg=WHITE,fg=INK,
                    padx=16,pady=10,height=5,width=18,bd=0,relief="flat",yscrollcommand=scroll.set)
        scroll.configure(command=self.log.yview)
        self.log.pack(fill="both",expand=True)
        for name,c in (("You",MUTED),("Circuit",SEA),("Guide","#88551C")):
            self.log.tag_configure(name,font=("Segoe UI",9,"bold"),foreground=c,spacing1=7,spacing3=2)
        self.log.tag_configure("note",font=("Segoe UI",10),foreground=MUTED,spacing3=7)
        self.log.tag_configure("chat",spacing3=6)
        self.write("Guide","Teach a name with the red dot on one card. Shuffle, click the same shape and ask who it is. Blank the cards before asking for a drawing.")
        self.write("Guide","Try one word up to 12 letters. The speaker knows dog, cat, friend, teacher, sister and brother. This lab works best with open strokes.")
        self.write("Guide","Save keeps the model state, including names and drawings, on this computer. The chat shown here is never replayed.")
        row=tk.Frame(desk,bg=SOFT)
        row.pack(fill="x")
        label(row,"SHOW",MUTED,SOFT,9,True).pack(side="left",padx=(1,6))
        for t,k in (("Shuffle","mix"),("Blank","blank"),("New cards","deck"),("Sketch","sketch")):
            button(row,t,lambda op=k:self.change(op)).pack(side="left",padx=2)
        table=tk.Frame(desk,bg=SOFT,height=149)
        table.pack(fill="x",pady=(8,9))
        table.pack_propagate(False)
        for i in range(3):
            c=tk.Canvas(table,bg=WHITE,width=124,height=145,highlightthickness=2,cursor="hand2")
            c.pack(side="left",fill="both",expand=True,padx=(0,5 if i!=2 else 0))
            c.bind("<Button-1>",lambda event,j=i:self.point(j))
            c.bind("<Configure>",lambda ev:self.paint_cards())
            self.photos.append(c)
        paper=tk.Frame(desk,bg=DEEP,padx=8,pady=6)
        paper.pack(fill="both",expand=True)
        head=tk.Frame(paper,bg=DEEP)
        head.pack(fill="x",padx=5)
        self.caption=tk.StringVar(value="CIRCUIT PEN")
        self.count=tk.StringVar(value="Waiting")
        label(head,"",MINT,DEEP,9,True,textvariable=self.caption).pack(side="left")
        label(head,"",WHITE,DEEP,9,textvariable=self.count).pack(side="right")
        self.canvas=tk.Canvas(paper,bg=DEEP,height=160,width=280,highlightthickness=0)
        self.canvas.pack(fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda _e:self.redraw())
        self.canvas.bind("<ButtonPress-1>",self.down)
        self.canvas.bind("<B1-Motion>",self.drag)
        self.canvas.bind("<ButtonRelease-1>",self.up)
        self.paint_cards()

    def write(self,who,text,tag="chat"):
        self.log.configure(state="normal")
        if who:
            self.log.insert("end",who.upper()+"\n",who)
        self.log.insert("end",text+"\n",tag)
        self.log.configure(state="disabled")
        self.log.see("end")

    def busy(self):
        return self.pending is not None or self.timer is not None

    def enable(self,on):
        for item in self.actions.values():
            item.configure(state="normal" if on else "disabled")

    def insert(self,phrase):
        self.entry.delete(0,"end")
        self.entry.insert("end",phrase)
        self.entry.focus_set()

    def paint_cards(self):
        for i,pad in enumerate(self.photos):
            visible=self.cards.images[i] if self.cards.shown else None
            card(pad,visible,self.cards.mark==i,i)

    def point(self,j):
        if self.busy():
            return
        self.cancel_sketch()
        self.cards.point(j)
        self.paint_cards()
        self.note.set("The circuit sees these cards only when you press Send.")

    def cancel_sketch(self):
        self.pressed=False
        self.sketch=False
        self.canvas.configure(cursor="")
        self.caption.set("CIRCUIT PEN")
        self.redraw()

    def change(self,op):
        if self.busy():
            return
        if op=="sketch" and not self.sketch:
            self.sketch=True
            self.dots=[]
            self.canvas.configure(cursor="cross")
            self.caption.set("SKETCH ONE LINE")
            self.note.set("Draw on the dark field. Release to put the line on the left card. Choose Sketch again to cancel.")
            self.redraw()
            return
        self.cancel_sketch()
        if op=="mix":
            self.cards.rearrange()
            self.note.set("Click the same shape in its new position, then choose Identify and Send.")
        if op=="blank":
            self.cards.blank()
            self.note.set("Nothing is visible. Ask the circuit to draw the name it just learned.")
        if op=="deck":
            self.cards.deck(self.cards.idx+1)
            self.note.set("The cards changed. The circuit still has its memory.")
        self.paint_cards()

    def gridpoint(self,e):
        k,u,v=geometry(self.canvas,10)
        return tuple(max(0,min(SIDE-1,int(t))) for t in ((e.x-u)/k,(e.y-v)/k))

    def down(self,e):
        if self.sketch and not self.busy():
            self.pressed=True
            self.dots=[self.gridpoint(e)]
            self.redraw()

    def drag(self,e):
        if self.pressed:
            here=self.gridpoint(e)
            if here!=self.dots[-1]:
                self.dots.extend(points(self.dots[-1],here))
                self.redraw()

    def up(self,e):
        if self.pressed:
            self.drag(e)
            self.pressed=False
            try:
                self.cards.insert(self.dots)
            except ValueError as exc:
                self.note.set(str(exc))
                return
            self.cancel_sketch()
            self.paint_cards()
            self.note.set("Your stroke is on the left card. Give it a name in a message.")

    def submit(self):
        if self.busy():
            return
        if self.sketch:
            self.note.set("Finish your line or choose Sketch again to cancel it.")
            return
        try:
            raw=standard(self.entry.get())
        except ValueError as exc:
            self.note.set(str(exc))
            return
        frame=self.cards.now()
        self.insert("")
        self.write("You",raw)
        self.enable(False)
        self.note.set("Running the local circuit…")
        self.pending=self.thread.submit(send,self.model,raw,frame)
        self.root.after(25,self.collect)

    def collect(self):
        if not self.pending.done():
            self.root.after(25,self.collect)
            return
        done,self.pending=self.pending,None
        try:
            receipt=done.result()
        except Exception:
            self.note.set("The model could not finish. Start a new session or resume a saved state.")
            self.enable(True)
            if self.testing:
                raise
            return
        self.receipt=receipt
        if receipt["heard"]!=receipt["line"]:
            self.write("","Heard    "+receipt["heard"],"note")
        self.write("Circuit",receipt["answer"] or "…")
        if receipt["go"]:
            self.visible=0
            self.strokes=list(positions(receipt))
            self.advance()
        else:
            self.enable(True)
            self.note.set("No pen command. The previous drawing stays in view." if self.strokes else
                          "Ready. The grey line shows the stimulus reaching the speaker.")
        if receipt["cap"]:
            self.note.set("The speaker reached the 96-character limit.")
        self.entry.focus_set()

    def advance(self):
        self.timer=None
        self.visible+=1
        self.redraw()
        if self.visible<len(self.strokes):
            self.timer=self.root.after(1 if self.testing else 16,self.advance)
        else:
            self.enable(True)
            self.note.set("Movement timed out." if str(STOP) not in self.receipt["film"]
                          else "Stroke complete. Every movement shown came from the circuit.")

    def redraw(self):
        c=self.canvas
        c.delete("all")
        k,u,v=geometry(c,10)
        c.create_rectangle(u,v,u+k*SIDE,v+k*SIDE,fill="#152F38",outline="#2D4A50")
        for j in range(4,SIDE,4):
            a=u+k*j
            b=v+k*j
            c.create_line(a,v,a,v+k*SIDE,fill="#203D47")
            c.create_line(u,b,u+k*SIDE,b,fill="#203D47")
        if self.sketch:
            self.count.set("Your input")
            line(c,self.dots,k,u,v,WHITE)
            return
        if not self.visible:
            self.count.set("Waiting")
            c.create_text(u+SIDE*k*.5,v+SIDE*k*.5,text="Waiting for a stroke",fill="#C6DAD8",
                          font=("Segoe UI",11))
            return
        moves=self.strokes[:self.visible]
        ink=[(x,y) for x,y,held in moves if held]
        line(c,ink,k,u,v,MINT)
        x,y,held=moves[-1]
        dot(c,u+(x+.5)*k,v+(y+.5)*k,max(3.,k*.63),SUN if held else WHITE)
        self.count.set(f"{len(moves)-1} ticks    /    {len(set(ink))} ink pixels")

    def manage(self,key):
        if self.busy():
            return
        try:
            if key=="save":
                self.model.save()
                self.note.set("Saved privately. The state can contain names and pictures.")
                return
            if key=="clear":
                self.model.clear()
                text="Fresh state. Earlier saves are unchanged."
            else:
                self.model.latest()
                text="Previous state restored. The display is blank. Try drawing the name again."
        except (ValueError,OSError) as exc:
            self.note.set(str(exc) if isinstance(exc,ValueError) else "Cannot open the private data folder.")
            return
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.configure(state="disabled")
        self.write("Guide",text)
        self.strokes=[]
        self.visible=0
        self.receipt=None
        self.insert("")
        self.cancel_sketch()
        if key=="clear":
            self.cards.deck(0)
        else:
            self.cards.blank()
        self.paint_cards()
        self.note.set(text)

    def close(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.thread.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    import tkinter as tk
    a=argparse.ArgumentParser()
    a.add_argument("--model",choices=TAGS,default="C1")
    a.add_argument("--test",action="store_true")
    opts=a.parse_args()
    torch.set_num_threads(1)
    try:
        m=Board(opts.model)
    except (OSError,ValueError):
        sys.exit("Missing or mismatched private weights. Read the Sight and Ink guide.")
    root=tk.Tk()
    if opts.test:
        root.withdraw()
    view=Window(root,m)
    if opts.test:
        from sight_test import controls
        try:
            controls(view)
        finally:
            view.close()
    else:
        root.mainloop()


if __name__=="__main__":
    main()
