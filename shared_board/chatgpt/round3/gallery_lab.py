"""Gallery Lab. A private pointer, a remembered sketch and a choice of reply."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gallery_core import (Session,REPLIES,THEMES,LOOKS,TAGS,ASK,STILL,TOP,trained,pair)
from sight_lab import (Desk,W,H,LEFT,TOP as UPPER,SQUARE,INK,AQUA,MUTE,LINE,WHITE,SOFT,
                       DARK,PAPER,SKY,LIME,ORANGE,FILL)

LABELS=("Mixed","Original","Nearest","Bicubic")


class Window(Desk):
    def __init__(self,root,tag):
        self.root=root
        self.tag=tag
        self.s=Session(trained(tag))
        root.title("Gallery Lab   /   Hybrid Circuit AI")
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        scale=min(1.16,.94*sw/W,.86*sh/H)
        root.geometry(f"{round(W*scale)}x{round(H*scale)}")
        root.minsize(760,558)
        self.cv=tk.Canvas(root,width=W,height=H,highlightthickness=0,bg=PAPER)
        self.cv.pack(fill="both",expand=True)
        self.cv.bind("<Configure>",self.resize)
        self.cv.bind("<Button-1>",self.click)
        self.cv.bind("<Motion>",self.pointer)
        root.bind("<Key>",self.key)
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.scale=1.
        self.dx=self.dy=0.
        self.job=None
        self.show=True
        self.refresh()

    def at(self,event):
        k,_=super().at(event)
        return (None if k=="place" else k),None

    def scene_point(self,x,y):
        return LEFT+2+4*x,UPPER+2+4*y

    def circle(self,x,y,r,colour,fill="",width=2):
        self.cv.create_oval(*self.loc(x-r,y-r),*self.loc(x+r,y+r),outline=colour,
                            fill=fill,width=max(1,round(width*self.scale)))

    def overlay(self):
        s=self.s
        if self.show and s.path:
            if s.stage in ("inspect","decide"):
                (x,y),_,_,_=s.path[-1]
                a,b=max(0,x-11),max(0,y-11)
                c,d=min(128,x+12),min(128,y+12)
                self.box(LEFT+a*4,UPPER+4*b,4*(c-a),4*(d-b),"",LIME,2)
            if s.stage=="question":
                for x,y in pair(s.live)[0].tolist():
                    self.circle(*self.scene_point(x,y),41,ORANGE)
            elif s.stage in ("moving","done") and s.chosen>=TOP:
                x,y=s.live.aim[0].tolist()
                self.circle(*self.scene_point(x,y),39,LIME)
            points=[self.loc(*self.scene_point(x,y)) for x,y in s.trail]
            if len(points)>1:
                self.cv.create_line(*[c for q in points for c in q],fill=SKY,width=2)
        a,b=self.scene_point(*s.hand[0].tolist())
        self.circle(a,b,7,DARK,WHITE)
        self.circle(a,b,3,AQUA,AQUA,1)

    def sketch(self,x,y):
        self.box(x,y,85,85,DARK)
        xy=[]
        for i,h in enumerate(self.s.pen):
            if not 0<=h<6:
                return
            a,b=x+12+12*i,y+12+12*h
            xy.extend(self.loc(a,b))
        self.cv.create_line(*xy,fill=SKY,width=max(1,round(self.scale*3)),joinstyle="round")
        for i,h in enumerate(self.s.pen):
            self.circle(x+12+12*i,y+12+12*h,2,WHITE,WHITE,1)

    def status(self):
        s=self.s
        if s.stage=="question":
            a,b=s.possibilities()
            return f"{a.capitalize()} or {b}?","Both replies begin at this same decision."
        if s.stage=="moving":
            return "Moving the pointer","The hand follows its selected location."
        if s.stage=="done":
            r=s.audit()
            title="Stayed still" if s.chosen==STILL else "Stopped" if s.chosen>=TOP else "Asked again"
            verdict="Pass" if r["passed"] else "Miss"
            label="match" if r["count"]==1 else "matches"
            note=f"{verdict}    /    {r['count']} visible {label}"
            if r["gap"] is not None:
                note+=f"    /    {r['gap']:.2f} px away"
            return title,note
        if s.stage=="decide":
            return "Six looks complete","Next it can move, wait or ask."
        if s.path:
            return "Inspecting the screen",f"Latest estimate     {s.path[-1][3]} pixels wide"
        return "Ready to look","Run the search or follow it one look at a time."

    def refresh(self):
        self.cv.delete("all")
        self.maps=[]
        self.buttons=[]
        s=self.s
        self.box(0,0,W,70,DARK)
        self.text(35,34,"Gallery Lab",28,WHITE,True)
        self.text(221,36,"Hybrid Circuit AI     /     A picture from memory",15,"#bad5d3")
        self.text(W-35,35,("Circuit" if self.tag[0]=="C" else "GRU")+"   /   seed "+self.tag[-1],15,WHITE,True,"e")
        self.text(36,98,"Simulated screen",17,INK,True)
        self.text(548,98,f"Set {s.number+1}     ·     Scene {s.turn+1} of 3     ·     Look {len(s.path)} of 6",14,MUTE,False,"e")
        self.render(s.screen[0].numpy()*255,LEFT,UPPER,SQUARE)
        self.overlay()
        self.box(36,636,512,41,DARK)
        for x,c,v in ((52,SKY,"Pointer path"),(180,LIME,"Focus"),(277,ORANGE,"Choices")):
            self.box(x,652,9,9,c)
            self.text(x+15,656,v,13,WHITE)
        self.text(533,656,"Guides on" if self.show else "Guides off",13,WHITE,False,"e")
        primary="Replay" if s.stage=="done" else "Pause" if self.job is not None else "Run"
        if s.stage=="question":
            self.button(36,695,173,"Reset search","reset")
        elif s.stage=="done":
            self.button(36,695,173,"Replay","play",True)
        else:
            self.button(36,695,91,primary,"play",True)
            self.button(135,695,74,"Step","step")
        self.button(217,695,112,"Next scene","scene")
        self.button(337,695,105,"New set","next")
        self.button(450,695,98,"Guides","overlay")
        self.text(580,98,"1     Teach an invented word",17,INK,True)
        self.text(580,134,f"The latest demonstration of “{s.word}”",15)
        self.button(580,153,196,"Preview only","preview",not s.keep)
        self.button(784,153,212,"Keep the change","keep",s.keep)
        for i,(screen,title) in enumerate(((1,"Before"),(3,"Held"),(4,"Released"))):
            x=580+142*i
            field=s.film[screen].view(8,8).numpy()
            tile=np.array([15.,36.,45.])+field[...,None]*[67.,170.,189.]
            self.render(tile,x,205,48)
            self.text(x+56,229,title,13,MUTE,True)
        self.bar(580,269,416,LINE)
        self.text(580,295,"2     Recall the picture",17,INK,True)
        self.text(580,325,s.command,14,MUTE)
        self.box(580,345,416,105,WHITE,LINE)
        self.sketch(590,355)
        self.text(695,372,s.question,16,MUTE)
        self.text(695,407,s.spoken or "—",27,AQUA,True)
        self.text(981,421,"Name and pen output",13,MUTE,False,"e")
        self.text(580,479,"3     Choose a view",17,INK,True)
        for j,(style,label) in enumerate(zip(THEMES,LABELS,strict=True)):
            self.button(580+106*j,501,98,label,style,style==s.theme)
        self.box(580,554,416,123,FILL)
        title,line=self.status()
        self.text(596,579,title,20,AQUA,True)
        self.text(596,607,line,14,INK)
        if s.stage=="question":
            for j,key in enumerate(s.possibilities()):
                self.button(596+j*194,628,188,key.capitalize(),key,True)
        elif s.stage=="done" and s.question_state is not None:
            self.button(596,628,381,"Restore the question","back",True)
        else:
            for j in range(LOOKS):
                self.box(596+j*65,639,55,7,AQUA if j<len(s.path) else WHITE)
            self.text(596,660,"Each look samples a 23 × 23 patch.",12,MUTE)
        self.button(580,695,196,"Original evidence","old",s.net.optics=="old")
        self.button(784,695,212,"Nearby sketches","all",s.net.optics=="all")

    def key(self,event):
        k={"space":"play","Return":"step","r":"reset","n":"next","o":"overlay",
           "Escape":"pause","s":"scene","p":"preview","k":"keep","b":"back",
           "x":"old" if self.s.net.optics=="all" else "all"}.get(event.keysym)
        if event.keysym in ("1","2") and self.s.stage=="question":
            k=self.s.possibilities()[int(event.keysym)-1]
        if k:
            self.act(k)

    def tick(self):
        self.job=None
        self.s.step()
        if self.s.stage not in ("done","question"):
            self.job=self.root.after(290 if self.s.stage in ("inspect","decide") else 30,self.tick)
        self.refresh()

    def act(self,key,arg=None):
        running=self.job is not None
        s=self.s
        if key!="overlay":
            self.pause()
        if key=="overlay":
            self.show=not self.show
        elif key=="play":
            if s.stage=="done":
                s.start(s.number,s.theme,s.turn,s.keep,s.visitor)
            if not running and s.stage!="question":
                self.job=self.root.after(1,self.tick)
        elif key=="step":
            if s.stage not in ("question","done"):
                s.step()
        elif key=="back":
            if s.question_state is not None:
                s.rewind()
        elif key in REPLIES:
            if s.stage=="question" and key in s.possibilities():
                s.respond(key)
                if s.stage=="moving":
                    self.job=self.root.after(1,self.tick)
        elif key!="pause":
            if key in ("old","all"):
                s.net.optics=key
            theme=key if key in THEMES else s.theme
            number=s.number+int(key=="next")
            keep=(key=="keep") if key in ("preview","keep") else s.keep
            turn=(s.turn+1)%3 if key=="scene" else 0 if key=="next" else s.turn
            s.start(number,theme,turn,keep,s.visitor)
        self.refresh()


def check_ui(win):
    root=win.root
    root.update_idletasks()

    def bounds():
        labels=[]
        for i in win.cv.find_all():
            if win.cv.type(i)!="text":
                continue
            a,b,c,d=win.cv.bbox(i)
            label=win.cv.itemcget(i,"text")
            assert a>=0 and b>=0 and c<=width and d<=height,label
            for x,y,u,v,name in labels:
                assert min(c,u)-max(x,a)<=1 or min(d,v)-max(y,b)<=1,(label,name)
            labels.append((a,b,c,d,label))

    def click(tag):
        match=[(x+z,y+t) for x,y,z,t,k in win.buttons if k==tag]
        assert len(match)==1,(tag,win.buttons)
        x,y=win.loc(match[0][0]/2,match[0][1]/2)
        e=type("Input",(),dict(x=x,y=y))
        win.pointer(e)
        win.click(e)
        bounds()

    questions=0
    win.s.start(5000,"mixed",0,True,0)
    for width,height in ((760,558),(1150,845),(1060,685)):
        win.resize(type("Size",(),dict(width=width,height=height)))
        for action in ("overlay","overlay","preview","keep","nearest","extra","old","all","plain","mixed","step","play","play","next"):
            click(action)
        for _ in range(3):
            win.act("reset")
            for _ in range(LOOKS+1):
                click("step")
            s=win.s
            if s.stage=="question":
                key=s.key()
                choices=s.possibilities()
                for term in choices:
                    click(term)
                    win.pause()
                    s.run()
                    win.refresh()
                    bounds()
                    click("back")
                    assert s.key()==key
                questions+=1
            else:
                win.pause()
                s.run()
                win.refresh()
                bounds()
                click("play")
                win.pause()
            click("scene")
        assert win.job is None
    assert questions
    print("Three layouts, all controls, real question, both replies and exact rewind checked")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--model",choices=TAGS,default="CPE1")
    opt=p.parse_args()
    torch.set_num_threads(1)
    root=tk.Tk()
    root.withdraw()
    window=Window(root,opt.model)
    if opt.test:
        try:
            check_ui(window)
        finally:
            window.close()
    else:
        root.deiconify()
        root.mainloop()
