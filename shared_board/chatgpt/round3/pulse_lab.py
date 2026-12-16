"""Local, interactive inspection of the actual R3T pulse."""
import argparse
import math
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
from visual_lab import (Window,W,H,INK,WHITE,BKG,SEA,DARK,DEEP,MUTED,MINT,SALMON,
                        LIGHT,LINE,diagram)
from pulse_core import Current,Stage,MODELS,TAG

GREY="#95babd"
SLATE="#2a4a52"
VIOLET="#7747af"
LILAC="#ede5fa"
STEPS=8


def locations():
    fixed={14:(81,313),15:(185,313),2:(306,313)}
    for i in range(5):
        fixed[3+i]=(72+72*i,207)
    for row,group in enumerate(((8,9,10,0),(11,12,13,1))):
        for j,v in enumerate(group):
            fixed[v]=(432+72*j,157+110*row)
    return fixed


class Lab(Window):
    def __init__(self,root,model):
        self.root=root
        root.title("Pulse Lab   /   Hybrid Circuit AI")
        ratio=min(.92*root.winfo_screenwidth()/W,.87*root.winfo_screenheight()/H,1.28)
        root.geometry(f"{round(W*ratio)}x{round(H*ratio)}")
        root.minsize(780,530)
        self.cv=tk.Canvas(root,width=W,height=H,highlightthickness=0,bg=BKG)
        self.cv.pack(fill="both",expand=True)
        self.scale=1.
        self.dx=self.dy=0.
        self.brain=Current(model)
        self.coords=locations()
        self.job=None
        self.cv.bind("<Configure>",self.resize)
        self.cv.bind("<Button-1>",self.tap)
        self.cv.bind("<Motion>",self.over)
        root.bind("<Key>",self.shortcut)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.deal(1)

    def deal(self,deck):
        self.stop()
        self.deck=deck
        self.stage=Stage(66017+deck)
        self.brain.clear()
        self.stage.introduce(self.brain)
        self.ask(self.stage.source)
        self.note="Three cards taught and shuffled. Play eight steps or press Space to take one."
        self.refresh()

    def shortcut(self,e):
        key={"space":"step","Return":"play","Escape":"pause","r":"ask",
             "b":"blank","c":"change","t":"type","n":"next","l":"loop"}.get(e.keysym)
        if key and e.widget in (self.root,self.cv):
            self.do(key)
            return "break"

    def stop(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None

    def close(self):
        self.stop()
        self.root.destroy()

    def ask(self,line,blank=False):
        frame=self.stage.image
        self.brain.hear(line,torch.zeros_like(frame) if blank else frame)
        self.line_in=line
        self.steps=0
        self.since=False
        self.blank=blank
        self.note="New input launches a fresh pulse. One step moves the existing charge."

    def advance(self,count):
        self.job=None
        if count>0:
            self.brain.wait()
            self.steps+=1
            if count>1:
                self.job=self.root.after(460,self.advance,count-1)
        self.refresh()

    def act(self,key):
        if key=="pause":
            self.note="Paused. The state is held until another instruction."
        elif key=="step":
            self.advance(1)
        elif key=="play":
            self.advance(STEPS)
        elif key=="again":
            self.deal(self.deck)
        elif key=="next":
            self.deal(1+self.deck%8)
        elif key in ("save","load"):
            self.brain.local(self.deck,key=="save")
            if key=="save":
                self.note="Pulse and internal image saved on this computer. One slot per deck and model."
            else:
                self.steps=0
                self.since=True
                self.line_in="Restored from local state"
                self.blank=not bool(self.brain.state.image.abs().max())
                self.note="Restored the exact current. The counter shows additional steps from here."
        elif key=="clear":
            self.brain.clear()
            self.blank=False
            self.since=False
            self.steps=0
            self.line_in="No input"
            self.note="Cleared. Teach again to replay the lesson, or restore the saved state."
        elif key=="type":
            line=simpledialog.askstring("Pulse Lab","Type a short line ending in a period.\n"
                                       "For example, "+self.stage.route[0]+"   or   "+self.stage.source,
                                       parent=self.root)
            if line and line.strip():
                self.ask(line.strip())
        elif key=="change":
            self.stage.redirect(self.brain)
            self.ask(self.stage.source)
            self.note="One new claim, “"+self.stage.route[1-self.stage.direction]+"”  Play again from the same source."
        elif key=="loop":
            self.ask(self.stage.loop)
            self.note="A cycle without a picture. Watch the two lower names trade charge."
        elif key in ("ask","blank"):
            self.ask(self.stage.source,key=="blank")
            if self.blank:
                self.note="All pixels zero. The spelling and drawing can still come from the stored features."
        elif key.startswith("node"):
            self.ask("follow "+self.stage.names[int(key[4:])]+".")
        else:
            raise ValueError("Unknown control")

    def do(self,key):
        pause=self.job is not None and key=="play"
        self.stop()
        try:
            self.act("pause" if pause else key)
        except (OSError,ValueError,IndexError) as e:
            self.note=("No saved state here. Save an example first." if isinstance(e,FileNotFoundError)
                       else "State left intact. "+("Unable to open this local file." if isinstance(e,OSError)
                                                  else str(e)))
        self.refresh()

    def wire(self,i,j,amplitude,high,reverse):
        x,y=self.coords[i]
        u,v=self.coords[j]
        length=math.hypot(u-x,v-y)
        if length<.01:
            self.dot(x,y-25,5,SALMON)
            return
        dx,dy=(u-x)/length,(v-y)/length
        curve=8 if reverse else 0
        if abs(y-v)<1 and abs(u-x)>120:
            curve=26
        start=self.coord(x+24*dx-curve*dy,y+24*dy+curve*dx)
        end=self.coord(u-26*dx-curve*dy,v-26*dy+curve*dx)
        width=3 if high else 1+min(amplitude,1.)
        colour=SALMON if high else ("#77b7b4" if amplitude>.5 else SLATE)
        self.cv.create_line(*start,*end,fill=colour,width=width*self.scale,arrow="last",
                            arrowshape=tuple(x*self.scale for x in (7,8,4)))

    def circuit(self,charge,flow):
        self.box(24,81,689,350,DARK)
        self.txt(44,109,"TRAVELLING CHARGE",12,MINT,True)
        self.txt(692,109,"Click a name to launch from there",13,GREY,False,"e")
        for i,j in (flow>.035).nonzero().tolist():
            self.wire(i,j,float(flow[i,j]),float(charge[i])>.35,bool(flow[j,i]>.035))
        for i,(x,y) in self.coords.items():
            strength=float(charge[i])
            active=strength>.12
            if active:
                self.dot(x,y,29,SALMON)
            self.dot(x,y,24,MINT if active else SLATE)
            if active:
                self.dot(x,y,21,DEEP)
            label=self.txt(x,y,self.stage.names[i],15,WHITE,True,"center","Consolas")
            self.targets["node"+str(i)]=(x-24,y-24,x+24,y+24,label)
        self.txt(132,351,"Loop",12,GREY,False,"center")
        self.txt(306,351,"Earlier answer",12,GREY,False,"center")
        self.txt(692,336,"Mean of four address banks",12,GREY,False,"e")
        self.line([43,367,692,367],SLATE,1)
        self.txt(44,400,"+"+str(self.steps) if self.since else str(self.steps),26,WHITE,True)
        self.txt(100,398,"since restore" if self.since else "steps",14,GREY)
        best=int(charge.argmax())
        pct=100*float(charge[best])
        name=self.stage.names[best] if pct>.01 else "—"
        self.txt(267,398,"Peak",14,GREY)
        self.txt(311,398,name+"    "+f"{pct:.2f}%",17,SALMON,True)
        self.txt(690,398,"Rate   "+f"{float(self.brain.state.rate.item()):.4f}",14,GREY,False,"e")

    def cards(self):
        # Report the model's actual four-way decision even if it disagrees
        # with the name and drawing. Their decoders always emit a guess.
        pos,name,shape=self.brain.answer()
        evidence=float((self.brain.state.charge.unsqueeze(-2)@
                       self.brain.state.sensory.links[...,-1:]).mean())
        guess=evidence<.3
        self.box(730,81,318,190,WHITE,LINE)
        self.txt(747,109,"INPUT",12,SEA,True)
        self.txt(1030,109,"Blank frame" if self.blank else "Shuffled cards",13,MUTED,False,"e")
        for j in range(3):
            x=793+96*j
            self.box(x-43,132,86,86,MINT if j==pos else DEEP)
            v=self.stage.image[:,15*j:15*j+15]
            if self.blank:
                v=torch.zeros_like(v)
            pixels=max(1,int(5*self.scale))
            img=tk.PhotoImage(data=photo(v,pixels),format="PPM")
            self.photos.append(img)
            self.cv.create_image(*self.coord(x,175),image=img)
            self.txt(x,243,"Chosen" if j==pos else str(j+1),14,SEA if j==pos else MUTED,
                     j==pos,"center")
        self.box(730,284,318,147,DEEP)
        self.txt(747,308,"READOUT",12,GREY,True)
        self.txt(1030,308,"Low signal" if guess else "Picture signal",13,SALMON if guess else MINT,
                 False,"e")
        self.txt(748,352,name,26,WHITE,True,"w","Consolas")
        self.txt(748,389,"No card" if pos==3 else "Card "+str(pos+1),16,GREY)
        diagram(self,882,335,143,72,shape)

    def refresh(self):
        self.cv.delete("all")
        self.targets={}
        self.photos=[]
        self.box(0,0,W,62,WHITE,r=0)
        self.txt(25,31,"Pulse Lab",24,INK,True)
        self.txt(155,32,"R3T   /   "+self.brain.tag+"    ·    CPU    ·    local",14,SEA,True)
        self.txt(627,31,f"Deck {self.deck} of 8",14,MUTED,True,"e")
        for j,(key,label) in enumerate([("next","Next deck"),("save","Save"),("load","Restore"),("clear","Clear")]):
            self.button(key,646+102*j,13,95,36,label)
        charge,flow=self.brain.view(self.stage.names)
        self.circuit(charge,flow)
        self.cards()
        self.box(24,449,1024,171,WHITE,LINE)
        self.txt(42,476,"LAST INPUT",12,SEA,True)
        line=self.line_in
        self.txt(152,476,line if len(line)<=64 else line[:61]+"…",17,INK,True)
        self.txt(1027,476,"Space takes one step",13,MUTED,False,"e")
        actions=[("play",139,"Pause" if self.job else "Play 8 steps","solid"),
                 ("step",94,"Step","cool"),("ask",110,"Ask again","base"),
                 ("change",155,"Change clue","base"),("blank",144,"Blank query","base"),
                 ("loop",116,"Try loop","base"),("again",157,"Teach again","base")]
        x=42
        for key,width,label,style in actions:
            self.button(key,x,506,width,46,label,style)
            x+=width+11
        self.txt(42,585,self.note,15,MUTED,width=832)
        self.button("type",896,566,133,38,"Type a line","dark")
        self.txt(25,647,"What to watch",15,SEA,True)
        self.txt(25,676,"Orange marks the travelling signal. Arrows show learned links above 3.5%. A new message starts a fresh pulse.",14,MUTED)
        self.txt(25,698,"The word and line always show the model’s guesses, even at low signal. Try “"+self.stage.route[0]+"” then Ask again.",14,MUTED)


def smoke(root,ui):
    original=visual_circuit.HOME
    messages=simpledialog.askstring
    with tempfile.TemporaryDirectory() as temp:
        try:
            visual_circuit.HOME=Path(temp)
            for width,height in ((1072,726),(800,550),(1366,768)):
                ui.resize(type("Test",(),{"width":width,"height":height})())
                for k,(x,y,u,v,t) in ui.targets.items():
                    assert 0<=x<u<=W and 0<=y<v<=H
                    l,a,r,b=ui.cv.bbox(t)
                    x,y=ui.coord(x,y)
                    u,v=ui.coord(u,v)
                    assert x-1<=l<=r<=u+1 and y<=a<=b<=v,(k,(x,y,u,v),(l,a,r,b))
                assert len(ui.targets)==28
            for index in range(1,9):
                ui.deal(index)
                stage=ui.stage
                ui.do("play")
                assert ui.job is not None and ui.steps==1
                ui.do("play")
                assert ui.job is None
                for _ in range(3):
                    ui.do("step")
                before=ui.brain.record()
                ui.do("save")
                ui.do("clear")
                ui.do("load")
                assert before==ui.brain.record() and ui.since
                for _ in range(4):
                    ui.do("step")
                result=ui.brain.answer()
                ui.do("blank")
                ui.brain.wait(8)
                blank=ui.brain.answer()
                assert ui.blank and blank[1:]==result[1:]
                ui.do("change")
                ui.brain.wait(8)
                changed=ui.brain.answer()
                if ui.brain.tag==TAG:
                    assert result[0]!=changed[0] and max(result[0],changed[0])<3
                    assert result[1]==stage.names[stage.direction]
                    assert changed[1]==stage.names[1-stage.direction]
                print(index,result[:2],changed[:2],flush=True)
                ui.do("loop")
                ui.brain.wait(8)
                assert ui.brain.answer()[0]==3
                ui.do("node3")
                ui.do("ask")
                ui.do("again")
                f,_=visual_circuit.snapshot_files("pulse",ui.brain.tag+"_"+str(index))
                f.with_suffix(".state").write_bytes(b"wrong")
                old=ui.brain.record()
                ui.do("load")
                assert old==ui.brain.record() and "intact" in ui.note
                simpledialog.askstring=lambda *a,**kw:"too long "*12
                ui.do("type")
                assert old==ui.brain.record() and "intact" in ui.note
                simpledialog.askstring=lambda *a,**kw:stage.route[stage.direction]
                ui.do("type")
                assert ui.line_in==stage.route[stage.direction]
                ui.do("next")
                assert ui.deck==index%8+1
            print("controls, layouts, interruption, saved and corrupt state checked")
        finally:
            visual_circuit.HOME=original
            simpledialog.askstring=messages
            ui.close()


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=MODELS,default=TAG)
    cli.add_argument("--test",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1)
    root=tk.Tk()
    root.withdraw()
    ui=Lab(root,args.model)
    if args.test:
        smoke(root,ui)
    else:
        root.deiconify()
        root.mainloop()
