"""Branch Lab. See a live charge keep two alternatives, then join a new clue."""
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
from branch_core import Branch,Room,MODELS,TAG
from pulse_lab import Lab,GREY,SLATE

SKY="#bcdffe"
PATH="#46626b"


class Workshop(Lab):
    def __init__(self,root,model):
        self.root=root
        root.title("Branch Lab   /   Hybrid Circuit AI")
        ratio=min(.92*root.winfo_screenwidth()/W,.87*root.winfo_screenheight()/H,1.28)
        root.geometry(f"{round(W*ratio)}x{round(H*ratio)}")
        root.minsize(780,530)
        self.cv=tk.Canvas(root,width=W,height=H,highlightthickness=0,bg=BKG)
        self.cv.pack(fill="both",expand=True)
        self.scale=1.
        self.dx=self.dy=0.
        self.brain=Branch(model)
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
        self.stage=Room(14521+deck)
        self.brain.clear()
        self.stage.lesson(self.brain)
        self.ask(self.stage.first)
        self.note="First clue loaded. Play to see its two destinations. Add another clue to see which paths agree."
        self.refresh()

    def shortcut(self,e):
        key={"space":"step","Return":"play","Escape":"pause","r":"again",
             "b":"blank","t":"type","n":"next","1":"choice0","2":"choice1",
             "3":"choice2","s":"save","l":"load"}.get(e.keysym)
        if key and e.widget in (self.root,self.cv):
            self.do(key)
            return "break"

    def act(self,key):
        if key=="play":
            self.note="Each tick moves the live charge along its links. Press Enter to pause."
            self.advance(8)
        elif key.startswith("choice") or key=="blank":
            j=1 if key=="blank" else int(key[-1])
            self.ask(self.stage.choice[j],blank=key=="blank")
            self.note=("Final frame blank. Play to see the model’s spelling and drawing from memory."
                       if key=="blank" else "New clue added to the same pulse. Play again to let the paths meet.")
        elif key=="noise":
            self.ask(self.stage.filler)
            self.note="An irrelevant instruction. Check whether it changes the split."
        elif key=="redirect":
            self.ask(self.stage.redirect)
            self.note="A direct request replaces the earlier choice. Play again to see where it leads."
        elif key=="type":
            v=simpledialog.askstring("Branch Lab","Try another cue or connection.\n"
                    "For example, enter “"+self.stage.choice[1]+"” or “"+self.stage.redirect+"”",
                    parent=self.root)
            if v and v.strip():
                self.ask(v.strip())
                self.note="Your message reached the circuit. Unfamiliar wording can give wrong results."
        elif key in ("step","again","next","pause","save","load"):
            super().act(key)
        else:
            raise ValueError("Unknown action.")

    def network(self):
        current,links=self.brain.view(self.stage.names[:15])
        self.box(24,81,689,350,DARK)
        self.txt(47,108,"CLUES",12,SKY,True)
        self.txt(343,108,"LEARNED CONNECTIONS",12,GREY,True,"center")
        self.txt(690,108,"PICTURE CHARGE",12,MINT,True,"e")
        for i,j in (links>.035).nonzero().tolist():
            self.wire(i,j,float(links[i,j]),float(current[i])>.12,bool(links[j,i]>.035))
        for i,(x,y) in self.coords.items():
            strength=float(current[i].clamp(0,1))
            if strength>.02:
                self.dot(x,y,27+4*strength,SALMON)
            color=SKY if 3<=i<=5 else (MINT if i<3 else PATH)
            self.dot(x,y,24,color)
            self.dot(x,y,21,DEEP)
            self.txt(x,y,self.stage.names[i],16,WHITE,True,"center","Consolas")
            if i<3:
                self.txt(689,y,f"{strength:.1%}",16,SALMON if strength>.1 else GREY,True,"e","Consolas")
                self.line([622,y+18,689,y+18],PATH,4)
                if strength>.005:
                    self.line([622,y+18,622+67*strength,y+18],MINT,4)
        self.line([45,372,690,372],SLATE,1)
        self.txt(46,401,("+" if self.since else "")+str(self.steps),22,WHITE,True)
        self.txt(110,401,"ticks since restore" if self.since else "ticks since input",14,GREY)
        self.txt(690,401,"Orange rings show the actual moving signal",14,GREY,False,"e")

    def read(self):
        p,name,drawing=self.brain.answer()
        self.box(730,81,318,190,WHITE,LINE)
        self.txt(748,109,"PIXELS",12,SEA,True)
        self.txt(1030,109,"Blank input" if self.blank else "After shuffling",13,MUTED,False,"e")
        for j in range(3):
            x=793+96*j
            selected=p==j and not self.blank
            self.box(x-43,132,86,86,MINT if selected else DEEP)
            rgb=self.stage.image[:,15*j:15*j+15] if not self.blank else self.stage.dark[:,:15]
            px=max(1,int(5*self.scale))
            img=tk.PhotoImage(data=photo(rgb,px),format="PPM")
            self.photos.append(img)
            self.cv.create_image(*self.coord(x,175),image=img)
            self.txt(x,243,"Chosen" if selected else str(j+1),14,SEA if selected else MUTED,
                     selected,"center")
        self.box(730,284,318,147,DEEP)
        self.txt(748,310,"OUTPUT",12,GREY,True)
        choice="No card" if p==3 else ("Raw slot " if self.blank else "Card ")+str(p+1)
        self.txt(1030,310,choice,14,MINT if p!=3 and not self.blank else SALMON,True,"e")
        self.txt(748,351,name,27,WHITE,True,"w","Consolas")
        caption="Blank guess" if self.blank else ("Raw guess" if p==3 else "Name & pen")
        self.txt(748,391,caption,15,GREY)
        diagram(self,881,335,145,72,drawing)

    def refresh(self):
        self.cv.delete("all")
        self.targets={}
        self.photos=[]
        self.box(0,0,W,62,WHITE,r=0)
        self.txt(24,31,"Branch Lab",24,INK,True)
        self.txt(184,32,"R3XR   /   "+self.brain.tag+"     ·     local CPU",14,SEA,True)
        self.txt(597,31,f"Deck {self.deck} of 8",14,MUTED,True,"e")
        for i,(key,title) in enumerate([("next","Next deck"),("save","Save"),("load","Restore"),("again","Restart")]):
            self.button(key,617+110*i,13,102,36,title)
        self.network()
        self.read()
        self.box(24,450,1024,169,WHITE,LINE)
        self.txt(43,476,"LAST INPUT",12,SEA,True)
        self.txt(155,476,self.line_in if len(self.line_in)<=62 else self.line_in[:59]+"…",16,INK,True)
        self.txt(1026,476,"Space steps once",13,MUTED,False,"e")
        self.button("play",42,504,130,46,"Pause" if self.job else "Play 8 ticks","solid")
        self.button("step",181,504,69,46,"Step","cool")
        for i in range(3):
            label=self.stage.names[i+3]
            self.button("choice"+str(i),259+105*i,504,96,46,"Add "+label,"dark")
        self.button("blank",574,504,124,46,"Blank + "+self.stage.names[4],"cool")
        self.button("noise",707,504,96,46,"Distract")
        self.button("redirect",812,504,93,46,"Replace")
        self.button("type",914,504,114,46,"Type a line")
        self.txt(44,584,self.note,15,MUTED,width=960)
        self.txt(25,645,"Try a different ending",15,SEA,True)
        a,b,c=self.stage.names[3:6]
        self.txt(25,672,"Play, save the split, add "+b+" and play again. Restore and try "+c+
                 ". Adding "+a+" again leaves two valid possibilities.",14,MUTED)
        self.txt(25,696,"Words and sketches are raw outputs. Ignore the slot on blank input. Unfamiliar wording can change the result.",14,MUTED)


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
                ui.do("play")
                assert ui.steps==1 and ui.job is not None
                ui.do("play")
                assert ui.job is None
                for _ in range(7):
                    ui.do("step")
                ui.do("noise")
                saved=ui.brain.record()
                ui.do("save")
                info=[]
                for key in ("choice1","choice2","choice0","blank","redirect"):
                    ui.do("load")
                    assert ui.brain.record()==saved and ui.since
                    ui.do(key)
                    ui.brain.wait(8)
                    ui.refresh()
                    info.append(ui.brain.answer())
                assert info[0][1:]==info[3][1:]
                assert len({info[j][0] for j in (0,1,4)})==3
                assert info[2][0]==3
                for j,k in ((0,2),(1,1),(4,0)):
                    assert info[j][0]<3 and info[j][1]==room.names[k]
                print(deck,room.first,room.choice,*[i[:2] for i in info],flush=True)
                f,_=visual_circuit.snapshot_files("branches",ui.brain.tag+"_"+str(deck))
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
            print("resize, play, pause, add, blank, noise, redirect, save, resume and rejection checked")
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
