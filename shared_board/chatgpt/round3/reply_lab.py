"""Reply Lab. Run to the first decision, interrupt, save, and try different replies."""
import argparse
from pathlib import Path
import sys
import tempfile
import tkinter as tk
from tkinter import simpledialog

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import visual_circuit
from visual_circuit import photo
from visual_lab import W,H,INK,WHITE,BKG,SEA,DARK,DEEP,MUTED,MINT,SALMON,LIGHT,LINE,diagram
from branch_lab import Workshop as Previous
from reply_core import Reply,Room,MODELS,TAG,START,WAIT,ASK,REPORT,DECLINE,TICKS,NAMES
from pulse_lab import Lab,GREY,SLATE

SKY="#bcdffe"
PATH="#46626b"


class Workshop(Previous):
    def __init__(self,root,model):
        self.root=root
        root.title("Reply Lab   /   Hybrid Circuit AI")
        ratio=min(.92*root.winfo_screenwidth()/W,.87*root.winfo_screenheight()/H,1.28)
        root.geometry(f"{round(W*ratio)}x{round(H*ratio)}")
        root.minsize(780,530)
        self.cv=tk.Canvas(root,width=W,height=H,highlightthickness=0,bg=BKG)
        self.cv.pack(fill="both",expand=True)
        self.scale=1.
        self.dx=self.dy=0.
        self.brain=Reply(model)
        self.job=None
        self.coords={j+i:(x,167+i*81) for j,x in zip((3,6,9,12,0),(93,220,343,466,590))
                     for i in range(3)}
        self.cv.bind("<Configure>",self.resize)
        self.cv.bind("<Button-1>",self.tap)
        self.cv.bind("<Motion>",self.over)
        root.bind("<Key>",self.shortcut)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.deal(1)

    def deal(self,deck):
        self.stop()
        self.deck=deck
        self.stage=Room(START+deck)
        self.brain.clear()
        self.stage.lesson(self.brain)
        self.ask(self.stage.first)
        self.note="Press Enter. The circuit will wait for the signal to arrive before it asks for another clue."
        self.refresh()

    def shortcut(self,e):
        key={"space":"step","Return":"play","Escape":"pause","r":"again",
             "b":"absent","t":"type","n":"next","1":"choice0","2":"choice1",
             "3":"choice2","s":"save","l":"load","x":"redirect","d":"noise"}.get(e.keysym)
        if key and e.widget in (self.root,self.cv):
            self.do(key)
            return "break"

    def advance(self,count):
        self.job=None
        if self.brain.decision()[0]==WAIT and count>0:
            self.brain.wait()
            self.steps+=1
            count-=1
            if count and self.brain.decision()[0]==WAIT:
                self.job=self.root.after(390,self.advance,count)
                self.refresh()
                return
        action=self.brain.decision()[0]
        self.note=("Still waiting after this run. A press of Enter allows up to eight further ticks.",
                   "The model requested more evidence. Try one of the three names, or save the split first.",
                   "The model released an answer. Check its chosen card, three letters and sketch.",
                   "The model chose to decline. Give it a connected name or start a new deck.")[action]
        self.refresh()

    def act(self,key):
        if key=="play":
            self.note="Following the pulse. Choose another line at any time to interrupt it."
            self.advance(TICKS-1)
        elif key=="step":
            self.brain.wait()
            self.steps+=1
            self.note="One forced step. Press Enter to let the model choose how long to wait."
        elif key.startswith("choice"):
            self.ask(self.stage.choice[int(key[-1])])
            self.note="New evidence reached the same state. Press Enter to see the next decision."
        elif key=="noise":
            self.ask(self.stage.filler)
            self.note="An instruction to ignore a connection. Check its effect on the two alternatives."
        elif key=="redirect":
            self.ask(self.stage.redirect)
            self.note="A different request has arrived. Will the circuit follow it?"
        elif key=="absent":
            self.ask("follow "+self.stage.names[15]+".")
            self.note="This name has no picture or route. A good response is to decline."
        elif key=="type":
            v=simpledialog.askstring("Reply Lab","Enter a short instruction with a full stop.\n"
                    "Try “"+self.stage.choice[1]+"” or “"+self.stage.redirect+"”",
                    parent=self.root)
            if v and v.strip():
                self.ask(v.strip())
                self.note="Your words went to the circuit. New wording can produce a wrong response."
        elif key in ("again","next","pause","save","load"):
            Lab.act(self,key)
        else:
            raise ValueError("Unknown action.")

    def read(self):
        action,prob,answer=self.brain.decision()
        self.box(730,81,318,201,WHITE,LINE)
        self.txt(748,107,"PREDICTED OUTCOME",12,SEA,True)
        self.txt(1030,107,"No card  "+format(prob[3],".0%"),13,MUTED,False,"e")
        for j in range(3):
            x=793+96*j
            select=answer is not None and answer[0]==j
            self.box(x-43,129,86,86,MINT if select else DEEP)
            rgb=self.stage.image[:,15*j:15*j+15]
            px=max(1,int(5*self.scale))
            img=tk.PhotoImage(data=photo(rgb,px),format="PPM")
            self.photos.append(img)
            self.cv.create_image(*self.coord(x,172),image=img)
            self.txt(x,238,f"{prob[j]:.0%}",16,SEA if select else INK,True,"center")
            self.box(x-35,256,70,5,LINE,r=2)
            if prob[j]>.025:
                self.box(x-35,256,70*prob[j],5,SEA,r=1)
        self.box(730,295,318,136,DEEP)
        self.txt(748,320,"DECISION",12,GREY,True)
        label=("Wait","Ask","Report","Decline")[action]
        self.txt(1030,320,label,15,MINT if action!=WAIT else SALMON,True,"e")
        if action==ASK:
            question,shown=self.brain.question()
            self.txt(748,346,question,16,WHITE,True)
            if shown is not None:
                for j,row in enumerate(shown):
                    x=748+148*j
                    self.txt(x,391,"#"+str(row[0]+1),15,MINT,True)
                    diagram(self,x+31,370,95,40,row[5:])
            else:
                self.txt(748,392,"The alternatives are unclear.",14,GREY)
        elif answer is None:
            title=("Thinking…","Another clue?","","No route")[action]
            self.txt(748,362,title,22,WHITE,True)
            self.txt(748,401,"Caption for the model’s action",13,GREY)
        else:
            column,name,drawing=answer
            self.txt(748,363,name,25,WHITE,True,"w","Consolas")
            self.txt(748,398,"No card" if column==3 else f"Card {column+1}",14,MINT,True)
            diagram(self,881,349,145,58,drawing)

    def refresh(self):
        self.cv.delete("all")
        self.targets={}
        self.photos=[]
        self.box(0,0,W,62,WHITE,r=0)
        self.txt(24,31,"Reply Lab",24,INK,True)
        self.txt(184,32, "R3ASK   /   "+self.brain.tag+"     ·     local CPU",14,SEA,True)
        self.txt(597,31,f"Deck {self.deck} of 8",14,MUTED,True,"e")
        for i,(key,title) in enumerate([("next","Next deck"),("save","Save"),("load","Restore"),("again","Restart")]):
            self.button(key,617+110*i,13,102,36,title)
        self.network()
        self.read()
        self.box(24,450,1024,169,WHITE,LINE)
        self.txt(43,476,"LAST INPUT",12,SEA,True)
        self.txt(155,476,self.line_in if len(self.line_in)<=60 else self.line_in[:57]+"…",16,INK,True)
        self.txt(1026,476,"Enter runs  /  Space steps",13,MUTED,False,"e")
        self.button("play",42,504,130,46,"Pause" if self.job else "Run to choice","solid")
        self.button("step",181,504,69,46,"Step","cool")
        for i in range(3):
            label=self.stage.names[i+3]
            self.button("choice"+str(i),259+105*i,504,96,46,"Add "+label,"dark")
        self.button("absent",574,504,124,46,"Unlinked","cool")
        self.button("noise",707,504,96,46,"Distract")
        self.button("redirect",812,504,93,46,"Replace")
        self.button("type",914,504,114,46,"Type a line")
        self.txt(44,584,self.note,15,MUTED,width=960)
        self.txt(25,645,"Try two replies to the same question",15,SEA,True)
        a,b,c=self.stage.names[3:6]
        self.txt(25,672,"Run, save, add "+b+" and run. Restore, add "+c+
                 " and run. Adding "+a+" instead repeats the first clue.",14,MUTED)
        self.txt(25,696,"The question uses a fixed phrase. The circuit supplies the card choices, their names and both sketches.",14,MUTED)


def smoke(root,ui):
    home=visual_circuit.HOME
    ask=simpledialog.askstring
    with tempfile.TemporaryDirectory() as temp:
        try:
            visual_circuit.HOME=Path(temp)
            for width,height in ((1072,726),(800,550),(1366,768),(1920,1080)):
                ui.resize(type("Check",(),{"width":width,"height":height})())
                assert len(ui.targets)==13
                for key,(x,y,u,v,t) in ui.targets.items():
                    assert 0<=x<u<=W and 0<=y<v<=H
                    l,a,r,b=ui.cv.bbox(t)
                    x,y=ui.coord(x,y)
                    u,v=ui.coord(u,v)
                    assert x-1<=l<=r<=u+1 and y<=a<=b<=v,(key,(x,y,u,v),(l,a,r,b))
                for item in ui.cv.find_all():
                    if ui.cv.type(item)=="text":
                        l,a,r,b=ui.cv.bbox(item)
                        assert l>=0 and a>=0 and r<=width and b<=height
            for deck in range(1,9):
                ui.deal(deck)
                room=ui.stage
                def run():
                    ui.do("play")
                    for _ in range(9):
                        if ui.job is None:
                            return ui.brain.decision()
                        ui.stop()
                        ui.advance(8-ui.steps)
                    raise ValueError("Missed stop")
                assert len(ui.brain.question())==2
                ui.do("step")
                saved=ui.brain.record()
                ui.do("save")
                for key in ("choice1","choice2","choice0","absent","redirect","noise"):
                    ui.do("load")
                    assert ui.brain.record()==saved and ui.since
                    ui.do(key)
                    run()
                    assert ui.job is None
                ui.do("again")
                run()
                ui.refresh()
                for item in ui.cv.find_all():
                    if ui.cv.type(item)=="text":
                        l,a,r,b=ui.cv.bbox(item)
                        assert l>=0 and a>=0 and r<=width and b<=height
                ui.do("again")
                ui.do("play")
                if ui.job is not None:
                    ui.do("play")
                    assert ui.job is None
                f,_=visual_circuit.snapshot_files("reply",ui.brain.tag+"_"+str(deck))
                f.with_suffix(".state").write_bytes(b"truncated")
                old=ui.brain.record()
                ui.do("load")
                assert ui.brain.record()==old and "intact" in ui.note
                simpledialog.askstring=lambda *a,**kw:"bad "*20
                ui.do("type")
                assert ui.brain.record()==old and "intact" in ui.note
                simpledialog.askstring=lambda *a,**kw:room.first
                ui.do("type")
                assert ui.line_in==room.first
                ui.do("again")
                ui.do("next")
                assert ui.deck==deck%8+1
            print("resize, play, pause, add, unlinked, noise, redirect, save, resume and rejection checked")
        finally:
            visual_circuit.HOME=home
            simpledialog.askstring=ask
            ui.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--test",action="store_true")
    cli.add_argument("--model",choices=MODELS,default=TAG)
    arg=cli.parse_args()
    torch.set_num_threads(1)
    root=tk.Tk()
    root.withdraw()
    ui=Workshop(root,arg.model)
    if arg.test:
        smoke(root,ui)
    else:
        root.deiconify()
        root.mainloop()
