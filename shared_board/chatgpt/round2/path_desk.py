"""Circuit Paths. A private instrument for the CPB and CPJ interventions."""
from pathlib import Path
import argparse
import sys
import tkinter as tk
from tkinter import ttk
sys.path.insert(0,str(Path(__file__).resolve().parent))
from path_run import Instrument,torch,COLOURS,FAMILIES,PANELS,NAMES,VOTES

PAPER = "#f2f5f5"
INK = "#102c39"
SOFT = "#4b6370"
LINE = "#d8e2e6"
ACCENT = "#00685b"
MINT = "#d7f2e9"
GOLD = "#a44216"
PEACH = "#ffebdb"
WHITE = "#ffffff"
COLOUR = ("#ab2e49","#0a7057","#245cb8")
FACES = ("Segoe UI","Consolas")
SCREENS = ((880,640),(1024,720),(1336,872))


def codes_at(q,switches):
    result = [q]
    for j in range(3):
        result.append(result[-1]^((switches>>j)&1))
    return result


def name_at(j,b):
    return chr(65+2*j+b)


def answers_at(v,case,change):
    return int(v["cuts"][case,change[0],change[1]]) if change else int(v["clamp"][case])


class Window:
    def __init__(self,root,engine):
        self.root = root
        self.engine = engine
        self.problem = 0
        self.case = [1,1]
        self.query = 0
        self.order = "f"
        self.flip = 0
        self.layer = 2
        self.variant = 0
        self.cluster = "S"
        self.level = tk.IntVar(root,65)
        self.cache = None
        self.current = None
        self.error = None
        self.actions = []
        root.title("Circuit Paths")
        root.configure(bg=PAPER)
        root.minsize(*SCREENS[0])
        root.geometry("1040x730")
        root.report_callback_exception = self.exception
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Desk.TButton",padding=(10,6),font=("Segoe UI",-13),
                        background=WHITE,foreground=INK,bordercolor=LINE,
                        lightcolor=WHITE,darkcolor=WHITE)
        style.map("Desk.TButton",background=[("active",MINT)])
        style.configure("Accent.TButton",padding=(10,6),font=("Segoe UI Semibold",-13),
                        background=ACCENT,foreground=WHITE,bordercolor=ACCENT,
                        lightcolor=ACCENT,darkcolor=ACCENT)
        style.map("Accent.TButton",background=[("active","#03554e")])
        self.top = tk.Frame(root,bg=INK,height=62)
        self.top.pack(side="top",fill="x")
        tk.Label(self.top,text="Circuit Paths",font=("Segoe UI Semibold",-21),bg=INK,
                 fg=WHITE).pack(side="left",padx=(22,18),pady=12)
        self.modes = [ttk.Button(self.top,text=t,command=lambda j=j:self.tab(j),
                                 style="Desk.TButton") for j,t in enumerate(("Follow a path","Mix pulses"))]
        for btn in self.modes:
            btn.pack(side="left",padx=3)
        self.network = ttk.Combobox(self.top,values=tuple(FAMILIES[n[0]]+"  ·  "+n for n in NAMES),
                                    state="readonly",width=22,font=("Segoe UI",-13))
        self.network.current(NAMES.index(engine.name))
        self.network.bind("<<ComboboxSelected>>",self.change_model)
        self.network.pack(side="right",padx=(6,22))
        tk.Label(self.top,text="CP1",bg=INK,fg="#b1d5ce",font=("Segoe UI",-13)).pack(side="right")
        self.bar = tk.Frame(root,bg=PAPER)
        self.bar.pack(side="top",fill="x",padx=22,pady=(11,7))
        self.back = self.button(self.bar,"‹",lambda:self.move(-1),width=2)
        self.number = tk.Label(self.bar,text="",font=("Segoe UI Semibold",-13),width=15,bg=PAPER,fg=INK)
        self.number.pack(side="left")
        self.next = self.button(self.bar,"›",lambda:self.move(1),width=2)
        self.switch = tk.Frame(self.bar,bg=PAPER)
        self.reverse = self.button(self.switch,"Reverse order",self.reverse_order)
        self.switches = [self.button(self.switch,"Flip "+str(j+1),lambda j=j:self.toggle(j)) for j in range(3)]
        self.mode2 = tk.Frame(self.bar,bg=PAPER)
        self.picker = ttk.Combobox(self.mode2,values=tuple(PANELS.values()),state="readonly",
                                   width=19,font=("Segoe UI",-13))
        self.picker.current(0)
        self.picker.bind("<<ComboboxSelected>>",self.pick)
        self.picker.pack(side="left",padx=(6,12))
        self.splitters = [self.button(self.mode2,key,lambda j=j:self.split_case(j))
                          for j,key in enumerate(("Agree","Move A","Move B"))]
        self.bottom = tk.Frame(root,bg=PAPER)
        self.bottom.pack(side="bottom",fill="x",padx=22,pady=(5,15))
        self.controls = tk.Frame(self.bottom,bg=PAPER)
        self.ask = [self.button(self.controls,"Ask "+q,lambda j=j:self.question(j)) for j,q in enumerate("AB")]
        self.legend(self.controls,"Inspect")
        self.legs = [self.button(self.controls,t,lambda j=j:self.focus(j)) for j,t in enumerate(("First","Middle","Last"))]
        self.loud = tk.Frame(self.bottom,bg=PAPER)
        self.legend(self.loud,"A and B vs C")
        self.range = tk.Scale(self.loud,variable=self.level,command=self.slide,orient="horizontal",
                              from_=0,to=120,length=216,showvalue=False,resolution=1,bd=0,highlightthickness=0,
                              bg=PAPER,troughcolor=LINE,activebackground=MINT)
        self.range.pack(side="left",padx=6)
        self.levelText = tk.Label(self.loud,font=("Consolas",-15,"bold"),bg=PAPER,fg=INK,width=5)
        self.levelText.pack(side="left",padx=5)
        self.ratios = [self.button(self.loud,str(j)+"%",lambda j=j:self.ratio(j)) for j in (40,65,80)]
        self.button(self.bottom,"Reset",self.reset,side="right")
        self.board = tk.Canvas(root,bg=PAPER,highlightthickness=0,bd=0)
        self.board.pack(fill="both",expand=True)
        self.board.bind("<Configure>",lambda e:self.draw())
        self.board.bind("<Button-1>",self.act)
        self.board.bind("<Motion>",self.hover)
        self.root.bind("<Control-Tab>",lambda e:self.tab(1-self.problem))
        self.root.bind("<Prior>",lambda e:self.move(-1))
        self.root.bind("<Next>",lambda e:self.move(1))
        self.root.bind("<Escape>",lambda e:root.destroy())
        self.tab(0)

    def exception(self,kind,exc,tb):
        self.error = exc
        self.root.quit()
        print("View failed",kind.__name__,str(exc),file=sys.stderr)

    def legend(self,frame,s):
        tk.Label(frame,text=s,bg=PAPER,fg=SOFT,font=("Segoe UI",-13)).pack(side="left",padx=(12,6))

    @staticmethod
    def button(frame,text,fun,side="left",**params):
        b = ttk.Button(frame,text=text,command=fun,style="Desk.TButton",**params)
        b.pack(side=side,padx=2)
        return b

    @staticmethod
    def light(b,active):
        b.configure(style="Accent.TButton" if active else "Desk.TButton")

    def tab(self,j):
        self.problem = j
        for f in (self.switch,self.mode2,self.controls,self.loud):
            f.pack_forget()
        (self.switch,self.mode2)[j].pack(side="right")
        (self.controls,self.loud)[j].pack(side="left")
        self.refresh()

    def move(self,n):
        p = self.problem
        self.case[p] = (self.case[p]-1+n)%(96*(1+p))+1
        self.refresh()

    def reset(self):
        self.query,self.layer,self.flip,self.order = 0,2,0,"f"
        self.case,self.cluster,self.variant = [1,1],"S",0
        self.picker.current(0)
        self.level.set(65)
        self.refresh()

    def change_model(self,event=None):
        name = NAMES[self.network.current()]
        if self.engine.name != name:
            self.engine = Instrument(name)
        self.refresh()

    def question(self,j):
        self.query = j
        self.refresh()

    def toggle(self,j):
        self.flip ^= 1<<j
        self.refresh()

    def focus(self,j):
        self.layer = j
        self.refresh()

    def reverse_order(self):
        self.order = "r" if self.order=="f" else "f"
        self.refresh()

    def split_case(self,j):
        self.variant = j
        self.refresh()

    def pick(self,event=None):
        self.cluster = tuple(PANELS)[self.picker.current()]
        self.refresh()

    def slide(self,value=None):
        self.refresh()

    def ratio(self,n):
        self.level.set(n)
        self.refresh()

    def refresh(self):
        p = self.problem
        j = self.case[p]
        self.number.config(text=f"World {j} of {96*(1+p)}")
        self.levelText.config(text=str(self.level.get())+"%")
        self.light(self.reverse,self.order=="r")
        for i in range(2):
            for bs,x in ((self.ask,self.query),(self.modes,p)):
                self.light(bs[i],i==x)
        for i in range(3):
            self.light(self.switches[i],bool(self.flip&(1<<i)))
            self.light(self.legs[i],i==self.layer)
            self.light(self.splitters[i],i==self.variant)
            self.light(self.ratios[i],self.level.get()==(40,65,80)[i])
        args = (j,self.order,self.flip) if p==0 else (j,self.cluster,self.level.get())
        key = (self.engine.name,p,*args)
        if self.cache!=key:
            self.current = (self.engine.select,self.engine.mix)[p](*args)
            self.cache = key
        self.draw()

    def region(self,x1,y1,x2,y2,action):
        self.actions.append((x1,y1,x2,y2,action))

    def find(self,event):
        for x1,y1,x2,y2,action in self.actions:
            if x1<=event.x<=x2 and y1<=event.y<=y2:
                return action

    def hover(self,event):
        self.board.configure(cursor="hand2" if self.find(event) else "")

    def act(self,event):
        fn = self.find(event)
        if fn is not None:
            fn()

    def draw(self):
        self.w,self.h = self.board.winfo_width(),self.board.winfo_height()
        if self.w<700 or self.h<390:
            return
        self.actions = []
        self.board.delete("all")
        self.text_boxes = []
        if self.problem==0:
            self.show_path()
        else:
            self.show_mix()

    def box(self,x,y,w,h,fill=WHITE,stroke=LINE):
        self.board.create_rectangle(x,y,x+w,y+h,outline=stroke,fill=fill,width=1)

    def line(self,x,y,ex,ey,ink=LINE,width=1,arrow=False):
        self.board.create_line(x,y,ex,ey,width=width,fill=ink,arrow="last" if arrow else "none",
                               arrowshape=(10,12,5))

    def text(self,x,y,value,size=14,ink=INK,strong=False,anchor="w",mono=False):
        family = FACES[1] if mono else ("Segoe UI Semibold" if strong else FACES[0])
        i = self.board.create_text(x,y,text=value,fill=ink,font=(family,-size),anchor=anchor)
        self.text_boxes.append((value,self.board.bbox(i)))

    def swatch(self,x,y,label):
        self.board.create_oval(x,y-5,x+10,y+5,outline="",fill=COLOUR[label])
        self.text(x+17,y,COLOURS[label],14,COLOUR[label],True)

    def show_path(self):
        v = self.current
        w,h = self.w-44,self.h
        h1 = int(h*.41)
        mid = h1+12
        hd = h-mid-2
        q,j = self.query,self.layer
        self.box(22,0,w,h1)
        self.box(22,mid,w,hd)
        self.text(40,22,"Which colour does "+name_at(0,q)+" lead to?",18,INK,True)
        self.text(w+4,22,"Facts shown "+("last pair first" if self.order=="r" else "first pair first"),
                  13,SOFT,anchor="e")
        xx = [85+(w-160)*i/3 for i in range(4)]
        yy = [h1*.43,h1*.73]
        # Labels use only the inputs. The selected question highlights a logical
        # route, not an inferred ordering of hidden neural representations.
        for k in range(3):
            for a in (1-q,q):
                seq = codes_at(a,self.flip)
                active = a==q
                start,end = seq[k:k+2]
                x1,x2 = xx[k]+32,xx[k+1]-32
                y1,y2 = yy[start],yy[end]
                ink = (ACCENT if active else "#b5c6cd")
                self.line(x1,y1,x2,y2,ink,(5 if k==j else 3) if active else 2,True)
                self.region(x1+4,min(yy)-14,x2-4,max(yy)+14,lambda k=k:self.focus(k))
        for k,x in enumerate(xx):
            for a in (0,1):
                b = codes_at(a,self.flip)[k]
                y = yy[b]
                goal = int(v["goal"][a])
                label = name_at(k,b) if k<3 else COLOURS[goal]
                fill = WHITE if a!=q else (MINT if k<3 else COLOUR[goal])
                ink = (INK if a==q else SOFT) if k<3 else (WHITE if a==q else COLOUR[goal])
                edge = ACCENT if a==q and k<3 else LINE
                self.box(x-32,y-16,64,32,fill,edge)
                self.text(x,y,label,15,ink,True,"center")
                self.region(x-32,y-16,x+32,y+16,lambda a=a:self.question(a))
        for k in range(3):
            active = k==j
            self.text(.5*(xx[k]+xx[k+1]),h1-14,("First","Middle","Last")[k],
                      13,ACCENT if active else SOFT,active,"center")
        # For two alternate questions, remove the very same physical term.
        self.text(40,mid+21,"What happens if one contribution is removed?",16,INK,True)
        self.text(w+4,mid+21,"Three ticks per step   /   eight quiet ticks",13,SOFT,anchor="e")
        self.line(40,mid+42,w+4,mid+42)
        cols = (44,44+w*.20,44+w*.52,44+w*.73)
        for x,t in zip(cols,("Memory term","Squared current for "+name_at(0,q),"Answer for A","Answer for B")):
            self.text(x,mid+59,t,13,SOFT,True)
        step = (hd-124)/4
        width = .153*w
        bq = int(v["positions"][q,j])%2
        power = v["power"][q,j]
        peak = float(power.max())
        for row,a in enumerate((None,None,q,1-q)):
            cy = mid+74+(row+.5)*step
            if row<2:
                self.text(cols[0],cy,("Ordinary","Held fixed")[row],14,INK,row==1)
                self.text(cols[1],cy,("Writes continue","All contributions kept")[row],13,SOFT)
                outcome = v[("ordinary","clamp")[row]]
            else:
                slot = int(v["positions"][a,j])
                u = slot%2
                assert (u==bq)==(a==q)
                first = name_at(j,codes_at(a,self.flip)[j])
                shade,ink = (MINT,ACCENT) if a==q else (PAPER,SOFT)
                self.box(35,cy-step/2+2,w-26,step-4,shade,shade)
                self.text(cols[0],cy,f"Cut {first}  ·  fact {slot+1}",14,ink,True)
                self.box(cols[1],cy-3,width,6,"#d3dfe3","#d3dfe3")
                if peak>0:
                    self.box(cols[1],cy-3,width*float(power[u])/peak,6,ink,ink)
                self.text(cols[1]+width+12,cy,f"{power[u]:.4g}" if peak else "none",13,INK,mono=True)
                outcome = v["cuts"][:,j,u]
            for a in (0,1):
                self.swatch(cols[2+a],cy,int(outcome[a]))
                if outcome[a]!=v["goal"][a]:
                    self.text(cols[2+a]+76,cy,"miss",13,GOLD,True)
        info = "No changing links in this model. There is no contribution to remove."
        if peak:
            tone = "weaker" if power[bq]<power[1-bq] else ("stronger" if power[bq]>power[1-bq] else "tied")
            lead = "The highlighted route uses the "+tone+" contribution."
            if tone=="tied":
                lead = "The contributions have the same strength."
            kept = v["clamp"][q]
            if v["cuts"][q,j,bq]!=kept:
                info = lead+" Removing it changed the held answer."
            else:
                info = lead+" Removing it left the held answer unchanged."
        self.text(42,h-26,info,14,INK,True)

    def show_mix(self):
        w,h = self.w-44,self.h
        v,j = self.current,self.variant
        goals = v["colours"][j]
        count = len(goals)
        height = min(154,int(h*.24))
        y0 = height+12
        self.box(22,0,w,height)
        self.text(42,23,"Can two quieter questions win together?",18,INK,True)
        known = self.level.get() in (40,65,80)
        self.text(w+4,23,"Registered ratio" if known else "Free experiment",
                  14,ACCENT if known else GOLD,True,"e")
        for i,value in enumerate(goals):
            x = 42+i*(w-34)/count
            self.text(x,.55*height,"ABCD"[i]+("  ·  extra" if i==3 else "  →"),14,INK,True)
            self.swatch(x+(76 if i==3 else 42),.55*height,int(value))
        self.text(42,height-19,"Targets above. Same memory for every row below. Mixed questions have no single correct answer.",
                  13,SOFT)
        self.box(22,y0,w,h-y0-2)
        col = (42,42+.13*w,42+.48*w,42+.65*w)
        for x,t in zip(col,("Query","Pulse heights     A    B    C","Answer","Output scores")):
            self.text(x,y0+23,t,14,SOFT,True)
        self.text(w+4,y0+23,"R  G  B",13,SOFT,anchor="e",mono=True)
        self.line(40,y0+43,w+4,y0+43)
        step = (h-y0-95)/7
        for i,label in enumerate(VOTES):
            cy = y0+47+step*(i+.5)
            highlighted = i==6
            if highlighted:
                self.box(35,cy-step/2+1,w-26,step-2,MINT,MINT)
            self.text(col[0],cy," + ".join(label),14,ACCENT if highlighted else INK,True)
            for a,z in enumerate(v["heights"][i]):
                x = col[1]+a*.107*w
                width = w*.050
                self.box(x,cy-3,width,6,LINE,LINE)
                if z>0:
                    colour = COLOUR[int(goals[a])]
                    self.box(x,cy-3,width*z,6,colour,colour)
                self.text(x+width+5,cy,f"{z:.2f}",12,SOFT,mono=True)
            self.swatch(col[2],cy,int(v["answer"][i,j]))
            for b,score in enumerate(v["scores"][i,j]):
                self.text(col[3]+.098*w*b,cy,f"{score:6.2f}",14,COLOUR[b],strong=True,mono=True)
        ac,bc,abc = map(int,v["answer"][4:,j])
        if j==0 and ac==bc==goals[2] and abc==goals[0]:
            summary = "Here C beat A and B separately. A and B together changed the answer."
        elif j:
            summary = "One source changed. Compare the last row with Agree at the same ratio."
        else:
            summary = "Compare A + C and B + C with the final row. Every input has unit length."
        self.text(42,h-24,summary,14,INK,True)


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--model",choices=NAMES,default="C1")
    p.add_argument("--mix",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    engine = Instrument(args.model)
    root = tk.Tk()
    app = Window(root,engine)
    if args.mix:
        app.tab(1)
    root.mainloop()
    if app.error is not None:
        raise app.error


if __name__=="__main__":
    run()
