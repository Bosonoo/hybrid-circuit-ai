"""Local comparison of a real exchange with an imagined one. No OS control."""
import argparse
from pathlib import Path
import random
import sys
import tempfile
import tkinter as tk
from tkinter import simpledialog

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from possible import Display, Thought, TAG, speak, ACTIONS
import visual_circuit
from visual_lab import Window, W, H, SEA, DARK, WHITE, BKG, INK, LINE, MINT, DEEP, SALMON, MUTED, LIGHT, diagram

VIOLET = "#7353ba"
LAVENDER = "#eee9fd"


class Scenario(Window):
    def __init__(self, root, tag):
        self.root = root
        root.title("What If   /   Hybrid Circuit AI")
        f = min(.94*root.winfo_screenwidth()/W,.88*root.winfo_screenheight()/H,1.25)
        root.geometry(f"{round(W*f)}x{round(H*f)}")
        root.minsize(750,510)
        self.cv = tk.Canvas(root,width=W,height=H,highlightthickness=0,bg=BKG)
        self.cv.pack(fill="both",expand=True)
        self.cv.bind("<Configure>",self.resize)
        self.cv.bind("<Button-1>",self.tap)
        self.cv.bind("<Motion>",self.over)
        root.bind("<Key>",self.shortcut)
        self.scale = 1.
        self.dx = self.dy = 0.
        self.targets = {}
        self.photos = []
        self.brain = Thought(tag)
        self.deal(1)

    def deal(self, index):
        self.deck = index
        seed = 374587+index
        self.cards = Display(seed)
        self.names = random.Random(seed+143).sample(self.cards.options,3)
        self.pos,self.first,self.second=0,0,1
        self.brain.clear()
        self.scene=self.cards.layout()
        self.reset_view()
        self.note="Start with Teach all three. Shuffle the cards, imagine a swap and compare."
        self.refresh()

    def reset_view(self):
        self.locations = None
        self.drawing = None
        self.raw = None
        self.heading = "Waiting for input"
        self.detail = "Only the model supplies the answers."
        self.sent = ""

    def shortcut(self, e):
        key = {"t":"auto", "Return":"teach", "i":"imagine", "s":"commit",
               "c":"compare", "space":"shuffle", "d":"draw", "n":"reverse",
               "F2":"type", **{str(i+1):"first"+str(i) for i in range(3)}}.get(e.keysym)
        if key:
            self.do(key)

    @staticmethod
    def place(x):
        return "Unknown" if x==3 else "Card "+str(x+1)

    def readout(self):
        # Two utterances through the same live state, identical RGB.
        # These answer fields are presentation only. Neither is fed back.
        left=self.names[self.first]
        self.scene=self.cards.layout()
        a,x=speak(self.brain,"find",self.scene,left)
        b,y=speak(self.brain,"possible",self.scene,left)
        self.locations=(x[0],y[0])
        self.sent=a+"\n"+b
        self.note="Both questions used the same pixels. An imagined exchange leaves the real answer alone."

    def free(self,line):
        if not line:
            return
        frame=self.cards.layout()
        try:
            result=self.brain.step(line,frame)
        except ValueError:
            self.note="Use a short English line of up to ten words with simple punctuation."
            return
        self.reset_view()
        self.scene=frame
        self.sent=line
        self.raw=result
        self.heading=self.place(result[0])
        self.detail="Name output    "+result[1]
        self.note="All three raw outputs are visible. The listener only knows a small practice vocabulary."

    def do(self,key):
        f,g=self.names[self.first],self.names[self.second]
        if key=="deck":
            self.deal(self.deck%8+1)
            return
        if key.startswith("pick"):
            self.pos=int(key[-1])
            self.note="The amber border is your selection. Teach one word or ask for the selected card's name."
        elif key.startswith(("first","second")):
            idx=int(key[-1])
            if key.startswith("first"):
                if idx==self.second:
                    self.second=self.first
                self.first=idx
            else:
                if idx==self.first:
                    self.first=self.second
                self.second=idx
            self.reset_view()
            self.note="Compare asks about the first word. A swap always uses both words."
        elif key=="shuffle":
            self.cards.shuffle()
            self.scene=self.cards.layout()
            self.reset_view()
            self.note="Only the physical cards moved. Use Compare to ask where the first word belongs."
        elif key in ("save","load","clear"):
            try:
                if key=="clear":
                    self.brain.clear()
                    self.note="Live voltages cleared. Any saved copy is unchanged."
                else:
                    self.brain.local(self.deck,key=="save")
                    self.note=("Saved both views privately for this deck." if key=="save" else
                               "Restored both views. Compare on the current display.")
                if key!="save":
                    self.reset_view()
            except FileNotFoundError:
                self.note="This deck has no saved state yet."
            except (ValueError,OSError):
                self.note="Could not use this save. Live memory has been left intact."
        elif key=="type":
            line=simpledialog.askstring("Send a line","Type one command for the three unmarked cards.",
                                        initialvalue=ACTIONS["imagine"].format(f,g),parent=self.root)
            self.free(line)
        else:
            self.reset_view()
            if key=="compare":
                self.readout()
            elif key=="auto":
                # The three lessons use only the current left-to-right
                # presentation. No record of that binding is kept.
                for i,w in enumerate(self.names):
                    self.scene=self.cards.layout(i)
                    speak(self.brain,"teach",self.scene,w)
                self.sent="   ".join(self.names)+"    /    left to right"
                self.scene=self.cards.layout()
                self.heading="Three lessons sent"
                self.detail="One marked card per word."
                self.note="Try Shuffle, then Imagine and Compare. To make the change real, press Swap now."
            else:
                self.scene=self.cards.layout(self.pos if key in ("teach","reverse") else None)
                self.sent,result=speak(self.brain,key,self.scene,f,g)
                if key=="reverse":
                    self.heading=result[1]
                    self.detail="Three letters from the marked card."
                    self.note="The spelling head can guess even when a name is missing."
                elif key=="draw":
                    self.drawing=result[2]
                    self.heading=f
                    self.detail="Six heights from a blank input."
                    self.note="The model saw no cards on this step. The pen always attempts a line."
                else:
                    self.heading={"commit":"Real swap sent","imagine":"What if sent",
                                  "keep":"Keep request sent","teach":"Lesson sent"}[key]
                    self.detail="Use Compare to see the effect."
                    self.note={
                        "imagine":"The latest hypothetical replaces the last one. Check which card the model predicts.",
                        "commit":"Compare both views. Sending the same real swap again should undo it.",
                        "keep":"The keep request should change neither view. Try Compare.",
                        "teach":"The model saw one highlighted card. Teach the other words, then try a swap."
                    }[key]
        self.refresh()

    def refresh(self):
        self.cv.delete("all")
        self.targets,self.photos={},[]
        f,g=self.names[self.first],self.names[self.second]
        self.box(0,0,W,H,BKG,r=1)
        self.dot(38,34,5,SEA)
        self.txt(53,34,"HYBRID CIRCUIT AI     /     WHAT IF",12,SEA,True)
        self.txt(32,74,"Two names, two possibilities",30,INK,True)
        self.txt(583,58,f"Deck {self.deck} of 8",13,MUTED,True,"e")
        for name,x,w,label in [("deck",597,116,"Next deck"),("save",723,88,"Save"),
                               ("load",821,98,"Restore"),("clear",929,111,"Clear state")]:
            self.button(name,x,38,w,40,label,"cool" if name=="deck" else "base")
        self.box(32,111,622,312,WHITE,LINE,17)
        self.txt(54,145,"1    Teach the cards",19,INK,True)
        self.button("auto",310,125,191,40,"Teach all three","solid")
        self.button("shuffle",513,125,119,40,"Shuffle","cool")
        for i in range(3):
            a=52+i*197
            self.box(a,176,188,176,SALMON if self.pos==i else LINE,r=12)
            self.box(a+3,179,182,170,DEEP,r=10)
            self.patch(a+94,264,self.scene[:,i*15:(i+1)*15],10)
            self.targets["pick"+str(i)]=(a,176,a+188,352,None)
            self.txt(a+3,384,"Card "+str(i+1),15,INK,True)
            if self.locations:
                if self.locations[0]==i:
                    self.box(a+64,369,53,28,LIGHT,r=7)
                    self.txt(a+90,383,"Real",12,SEA,True,"center")
                if self.locations[1]==i:
                    self.box(a+122,369,66,28,LAVENDER,r=7)
                    self.txt(a+155,383,"What if",12,VIOLET,True,"center")
            elif self.pos==i:
                self.txt(a+184,384,"Selected",13,MUTED,anchor="e")
        self.box(32,437,622,213,WHITE,LINE,17)
        self.txt(54,469,"2    Choose a pair",19,INK,True)
        self.button("teach",392,451,239,38,"Teach "+f+" to card "+str(self.pos+1))
        for label,k,j,y in (("Ask about","first",self.first,505),("Exchange with","second",self.second,564)):
            self.txt(54,y+22,label,15,MUTED,True)
            for i,w in enumerate(self.names):
                self.button(k+str(i),211+143*i,y,134,45,w,"solid" if i==j else "base")
        self.txt(54,630,"Select a card above to teach one word or ask for its name.",13,MUTED)
        self.box(672,111,368,539,DARK,r=17)
        self.txt(694,144,"3    "+f+"   /   "+g,19,WHITE,True)
        self.button("type",912,125,106,36,"Type a line","cool")
        self.button("imagine",694,177,104,44,"Imagine","cool")
        self.button("commit",805,177,119,44,"Swap now","solid")
        self.button("keep",931,177,87,44,"Keep")
        self.button("compare",694,232,124,44,"Compare")
        self.button("reverse",825,232,109,44,"Name card")
        self.button("draw",941,232,77,44,"Draw")
        msg=self.sent or "One circuit    /    two views"
        if len(msg)>64:
            msg=msg[:61]+"..."
        self.txt(694,318,msg,14,MINT,True,family="Consolas",width=322)
        self.box(694,360,324,166,DEEP,r=11)
        if self.locations is not None:
            self.txt(714,388,"WHERE IS "+f.upper()+"?",12,WHITE,True)
            for pos,label,y,color in [(0,"Real",428,MINT),(1,"What if",484,"#c6b9fa")]:
                self.txt(714,y,label,16,color,True)
                self.txt(997,y,self.place(self.locations[pos]),23,WHITE,True,"e")
            self.line([714,455,997,455],"#2b484e",1)
        elif self.drawing is not None:
            diagram(self,719,385,274,111,self.drawing)
            self.txt(856,512,"BLANK INPUT    /    "+f.upper(),11,WHITE,True,"center")
        elif self.raw is not None:
            self.txt(714,387,self.heading,17,MINT,True)
            self.txt(998,387,self.detail,13,WHITE,anchor="e")
            diagram(self,719,414,274,89,self.raw[2])
        else:
            self.txt(856,423,self.heading,23,WHITE,True,"center")
            self.txt(856,460,self.detail,14,"#cfdfdd",anchor="center")
        self.txt(694,554,"Difference between views",14,WHITE,True)
        self.txt(1018,554,"4 × 64",13,"#bdd5d4",anchor="e")
        st=self.brain.state
        levels=(st.body.links[0,:,:,:16]-st.preview[0]).abs().amax(-1)
        for j,row in enumerate(levels.tolist()):
            for i,strength in enumerate(row):
                u=min(1,max(0,2*strength))
                colour="#%02x%02x%02x"%tuple(round(c+(v-c)*u) for c,v in zip((44,75,83),(255,181,95)))
                x,y=self.coord(696+5*i,573+10*j)
                self.cv.create_rectangle(x,y,x+3.9*self.scale,y+7*self.scale,fill=colour,outline="")
        self.txt(694,629,"Brighter rows differ more in memory.",13,"#b9d4d0")
        self.txt(34,685,self.note,14,INK,width=816)
        self.txt(1038,685,"Local CPU   /   "+self.brain.tag,13,MUTED,anchor="e")


def smoke(root,view):
    original=visual_circuit.HOME
    original.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=original) as tmp:
        visual_circuit.HOME=Path(tmp)
        try:
            for width in (790,1072,1340):
                view.deal(1)
                view.resize(type("E",(),dict(width=width,height=round(width*H/W))))
                view.inspect()
                for op in ("load","clear","pick0","teach","pick1","pick2","first1","first2",
                           "second0","second2","second1","first0","clear","auto","compare",
                           "shuffle","imagine","compare","keep","save","clear","load",
                           "compare","commit","compare","reverse","draw","deck"):
                    assert op in view.targets
                    view.do(op)
                    view.inspect()
                view.free("imagine swapping "+view.names[0]+" and "+view.names[1]+".")
                view.refresh()
                view.inspect()
                assert view.raw is not None
                before=view.brain.record()
                view.free("thislineistoolong")
                assert before==view.brain.record() and "up to ten" in view.note
            for i in range(1,9):
                view.deal(i)
                view.do("auto")
                view.do("shuffle")
                view.do("imagine")
                view.do("compare")
                before=view.locations
                saved=view.brain.record()
                view.do("save")
                view.do("clear")
                view.do("load")
                assert view.brain.record()==saved
                view.do("compare")
                assert view.locations==before
                view.do("commit")
                view.do("compare")
                print("deck",i,view.names,"real and possible",before,"committed",view.locations)
                assert before[0]!=before[1] and view.locations==(before[1],before[1])
                target,_=visual_circuit.snapshot_files("whatif",view.brain.tag+"_"+str(i))
                target.with_suffix(".state").write_bytes(b"corrupted")
                current=view.brain.record()
                view.do("load")
                assert view.brain.record()==current and "left intact" in view.note
        finally:
            visual_circuit.HOME=original
    root.destroy()
    print("UI transitions, geometry, saves and corrupt snapshot checks passed")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--model",choices=[f+"PE"+s for s in "123" for f in "CG"],default=TAG)
    cli.add_argument("--test",action="store_true")
    opt=cli.parse_args()
    torch.set_num_threads(1)
    root=tk.Tk()
    root.withdraw()
    ui=Scenario(root,opt.model)
    if opt.test:
        smoke(root,ui)
    else:
        root.deiconify()
        root.mainloop()
