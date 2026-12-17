"""Sight Lab. Watch a frozen visual circuit in a local pointing sandbox."""
import argparse
import tkinter as tk
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sight_core import Sight,THEMES,TAGS,ARMS,WORDS

W,H=1032,758
PAPER="#f4f5f0"
INK="#142f32"
AQUA="#08665d"
MUTE="#496365"
LINE="#ccd8d2"
DARK="#0e2429"
WHITE="#ffffff"
SKY="#44c9ff"
LIME="#b7fa56"
ORANGE="#fd9654"
FILL="#d7eee0"
SOFT="#e8ece6"
SQUARE=512
LEFT,TOP=36,124


class Desk:
    def __init__(self,root,tag):
        self.root=root
        self.s=Sight(tag)
        root.title("Sight Lab   /   Hybrid Circuit AI")
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        scale=min(1.16,.94*sw/W,.86*sh/H)
        root.geometry(f"{round(W*scale)}x{round(H*scale)}")
        root.minsize(740,544)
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
        self.buttons=[]
        self.maps=[]
        self.show=True
        self.note="Press Run or Space. Click the scene to move its small target."
        self.refresh()

    def resize(self,e):
        self.scale=min(e.width/W,e.height/H)
        self.dx=(e.width-W*self.scale)/2
        self.dy=(e.height-H*self.scale)/2
        self.refresh()

    def loc(self,x,y):
        return round(self.dx+x*self.scale),round(self.dy+y*self.scale)

    def text(self,x,y,value,size=13,colour=INK,bold=False,anchor="w"):
        self.cv.create_text(*self.loc(x,y),text=value,fill=colour,anchor=anchor,
            font=("Segoe UI",-max(8,round(size*self.scale)),"bold" if bold else "normal"))

    def box(self,x,y,w,h,colour,border=None,width=1):
        self.cv.create_rectangle(*self.loc(x,y),*self.loc(x+w,y+h),fill=colour,
                    outline=border or "",width=max(1,round(width*self.scale)))

    def bar(self,x,y,w,c):
        self.box(x,y,w,1,c)

    def button(self,x,y,w,label,tag,selected=False):
        self.box(x,y,w,35,AQUA if selected else WHITE,AQUA if selected else LINE)
        self.text(x+w/2,y+17,label,14,WHITE if selected else INK,True,"center")
        self.buttons.append((x,y,x+w,y+35,tag))

    def render(self,tile,x,y,side):
        m=max(1,round(side*self.scale))
        idx=np.arange(m)*len(tile)//m
        raw=tile[idx[:,None],idx[None]]
        if raw.ndim==2:
            raw=np.repeat(raw[:,:,None],3,axis=2)
        stream=f"P6\n{m} {m}\n255\n".encode()+np.clip(raw,0,255).astype(np.uint8).tobytes()
        photo=tk.PhotoImage(master=self.root,data=stream,format="PPM")
        self.maps.append(photo)
        self.cv.create_image(*self.loc(x,y),image=photo,anchor="nw")

    def overlay(self):
        # Outlines are painted in the UI, after the model has acted.
        if not self.show:
            return
        s=self.s
        for i,((cx,cy),n) in enumerate(zip(s.gaze,(24,16,8,8,8))):
            if cx<0:
                continue
            a,b=max(0,cx-n//2),max(0,cy-n//2)
            c,d=min(128,cx+n//2),min(128,cy+n//2)
            self.box(LEFT+a*4,TOP+b*4,(c-a)*4,(d-b)*4,"",(SKY,LIME,ORANGE)[min(i,2)],2)
        line=[self.loc(LEFT+(x+.5)*4,TOP+(y+.5)*4) for x,y in s.trail]
        if len(line)>1:
            self.cv.create_line(*[v for q in line for v in q],fill=SKY,width=2)
        if s.energy()>=.4:
            x,y=s.volts.aim[0].tolist()
            a,b=LEFT+4*x+2,TOP+4*y+2
            self.cv.create_oval(*self.loc(a-13,b-13),*self.loc(a+13,b+13),outline=LIME,width=2)

    def refresh(self):
        self.cv.delete("all")
        self.buttons=[]
        self.maps=[]
        s=self.s
        self.box(0,0,W,70,DARK)
        self.text(35,34,"Sight Lab",28,WHITE,True)
        self.text(184,36,"Hybrid Circuit AI     /     Simulated pointer",15,"#bad5d3")
        self.text(W-35,35,("Circuit" if s.tag[0]=="C" else "GRU")+"   /   seed "+s.tag[-1],15,WHITE,True,"e")
        self.text(LEFT,98,"Screen   /   128 × 128",17,INK,True)
        self.text(LEFT+SQUARE,98,f"Layout {s.number}     ·     Tick {s.time}     ·     {s.time*.02:.2f} s",14,MUTE,False,"e")
        self.render(s.board.render()*255,LEFT,TOP,SQUARE)
        self.overlay()
        self.box(LEFT,TOP+SQUARE,SQUARE,41,DARK)
        for x,c,v in ((52,SKY,"Cursor"),(156,LIME,"Focus"),(255,ORANGE,"Checks")):
            self.box(x,TOP+SQUARE+16,9,9,c)
            self.text(x+15,TOP+SQUARE+20,v,13,WHITE)
        self.text(LEFT+SQUARE-14,TOP+SQUARE+20,"Overlays on" if self.show else "Overlays off",13,WHITE,False,"e")
        self.button(36,695,109,"Pause" if self.job is not None else "Run","play",True)
        self.button(153,695,98,"One tick","step")
        self.button(259,695,82,"Reset","reset")
        self.button(349,695,90,"Next","next")
        self.button(447,695,101,"Overlays","overlay")
        x=580
        self.text(x,98,"What reaches the hand?",17,INK,True)
        for j,mode in enumerate(ARMS):
            self.button(x+106*j,124,99,WORDS[mode],mode,mode==s.mode)
        self.text(x,183,"Held brightness",14,MUTE,True)
        self.text(x+216,183,"Last change",14,MUTE,True)
        self.render(s.volts.surface[0].numpy()*255,x,201,192)
        event=s.volts.motion[0].numpy()
        shade=np.array([15.,34.,43.])+np.maximum(0,event[...,None])*[52.,201.,173.]
        shade+=np.maximum(0,-event[...,None])*[237.,103.,39.]
        self.render(shade,x+216,201,192)
        self.text(x,410,"32 × 32 block means",13,MUTE)
        self.text(x+216,410,"Mint rises, orange falls",13,MUTE)
        self.box(x,430,417,83,WHITE,LINE)
        ready=not s.late or s.time>=8
        verdict=("Ready" if s.time==0 else "Moving" if s.moving else "Still")
        self.text(x+15,454,verdict,20,AQUA,True)
        error=s.error()
        distance="No target" if error is None else f"Distance   {error:.2f} px"
        self.text(980,455,distance,15,INK,True,"e")
        self.text(x+15,490,f"Held signal   {s.energy():.2f}",14,MUTE)
        state="New fix" if s.accepted else "Awaiting detail" if not ready else "No new fix"
        self.text(980,490,state,14,MUTE,False,"e")
        for j,theme in enumerate(THEMES):
            self.button(x+j*141,531,135,theme.capitalize(),theme,s.theme==theme)
        self.button(x,576,206,"Delay first 8 ticks","late",s.late)
        self.button(x+214,576,203,"Remove target" if s.board.target is not None else "Add target","target")
        self.button(x,621,206,"Save this moment","save")
        self.button(x+214,621,203,"Restore","load")
        self.bar(x,681,417,LINE)
        self.text(x,700,self.note,13,INK,True)
        self.text(x,725,"Space to run or pause. Press S to save, L to restore.",13,MUTE)

    def at(self,event):
        x=(event.x-self.dx)/self.scale
        y=(event.y-self.dy)/self.scale
        for a,b,c,d,key in self.buttons:
            if a<=x<=c and b<=y<=d:
                return key,None
        if LEFT<=x<LEFT+SQUARE and TOP<=y<TOP+SQUARE:
            return "place",((x-LEFT)/4-.5,(y-TOP)/4-.5)
        return None,None

    def pointer(self,event):
        k,_=self.at(event)
        self.cv.configure(cursor="crosshair" if k=="place" else "hand2" if k else "")

    def click(self,event):
        k,arg=self.at(event)
        if k:
            self.act(k,arg)

    def key(self,event):
        k={"space":"play","Return":"step","r":"reset","n":"next",
           "s":"save","l":"load","Escape":"pause","o":"overlay",
           "1":"event","2":"blink","3":"level","4":"both","d":"late"}.get(event.keysym)
        if k:
            self.act(k)

    def tick(self):
        began=time.perf_counter()
        self.s.step()
        self.refresh()
        delay=max(1,round(20-1000*(time.perf_counter()-began)))
        self.job=self.root.after(delay,self.tick)

    def pause(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job=None

    def act(self,key,arg=None):
        s=self.s
        running=self.job is not None
        if key not in ("overlay","place","target"):
            self.pause()
        if key=="play":
            if not running:
                self.job=self.root.after(1,self.tick)
                self.note="Click inside the scene to redirect the target."
            else:
                self.note="Paused. Step once or restore a saved moment."
        elif key=="step":
            s.step()
            self.note="One simulated step is 20 milliseconds."
        elif key=="pause":
            self.note="Paused."
        elif key=="overlay":
            self.show=not self.show
        elif key=="save":
            s.bookmark=s.snapshot()
            self.note="Saved in memory. Try a different target."
        elif key=="load":
            if s.bookmark is None:
                self.note="Save a moment first."
            else:
                s.restore(s.bookmark)
                self.note="Same scene and same circuit state restored."
        elif key=="target":
            if s.board.target is None:
                s.board._new_target()
                self.note="A target appeared in the current scene."
            else:
                s.clear()
                self.note="The target has gone. Watch the response fade."
        elif key=="place":
            s.place(*arg)
            self.note="Same circuit state. Only the target moved."
        else:
            if key=="next":
                s.number+=1
            elif key=="late":
                s.late=not s.late
            elif key in THEMES:
                s.theme=key
            elif key in ARMS:
                s.mode=key
            else:
                assert key=="reset"
            s.reset()
            self.note="Restarted. Press Space to see the first response."
        self.refresh()

    def close(self):
        self.pause()
        self.root.destroy()


def check_ui(desk):
    # Programmatic interaction only inside the hidden Tk test window.
    root=desk.root
    root.update_idletasks()
    class Event:
        pass
    e=Event()
    for geometry in ((740,544),(1180,862),(1024,650)):
        desk.resize(type("Size",(),dict(width=geometry[0],height=geometry[1])))
        for key in ("event","step","blink","step","level","step","both","step",
                    "save","night","faint","late","next","target","target","overlay",
                    "play","pause","overlay","load"):
            if key=="save":
                original=desk.s.key()
            desk.act(key)
            for item in desk.cv.find_all():
                if desk.cv.type(item)=="text":
                    a,b,c,d=desk.cv.bbox(item)
                    assert a>=0 and b>=0 and c<=geometry[0] and d<=geometry[1],desk.cv.itemcget(item,"text")
        assert original==desk.s.key() and desk.job is None
        e.x,e.y=desk.loc(LEFT+140,TOP+270)
        desk.click(e)
        assert np.linalg.norm(desk.s.board.centre()-np.array([34.5,67.]))<2
        desk.act("load")
        assert desk.s.key()==original
        desk.act("reset")
    print("Tk map, all modes, moving the goal, controls, pause and exact restore passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--model",choices=TAGS,default="CPE1")
    opt=p.parse_args()
    torch.set_num_threads(1)
    root=tk.Tk()
    root.withdraw()
    window=Desk(root,opt.model)
    if opt.test:
        try:
            check_ui(window)
        finally:
            window.close()
    else:
        root.deiconify()
        root.mainloop()
