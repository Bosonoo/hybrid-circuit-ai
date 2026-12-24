"""STORYMARK. Numerical transition on two visible panels. No simulator or grader."""
from pathlib import Path
from typing import NamedTuple
import contextlib
import io
from hashlib import sha256
from zipfile import ZipFile
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageturnr_cell as older
import linocut_cell as picture
import storymark_cell as choice

PAPER=(144,76,173)
ZERO=np.zeros(3,np.float32)


class State(NamedTuple):
    core:object
    words:choice.Hearing
    pen:picture.Live
    mode:int
    decision:np.ndarray
    current:np.ndarray
    sheet:int


def rest():
    return picture.create(np.zeros(choice.WIDTH,np.float32))


def initial(net,pair):
    return State(older.initial(net,pair),net.contacts.initial(),rest(),0,ZERO.copy(),
                 np.zeros(choice.WIDTH+1,np.float32),0)


def read(net,state,item,pane,route):
    # A bare question can make use of the physical mouth's own echoes.
    # Other sources are ablations. No cue labels are available here.
    if route=="short":
        seen=older.observe(net.sensor.old,pane,state.core.working.impression)or ""
        evidence=net.contacts.eyes(seen)
    else:
        assert route=="carry"
        evidence=net.contacts.end(state.words)
    x,y=choice.voltage(net.choice,item.lag[131:643],evidence)
    mode,tool=choice.disposition(x,y)
    pen=rest()
    if mode==2:pen.goal[tool]=1.
    return state._replace(mode=mode,decision=x,current=y,sheet=0,pen=pen)


def select(net,rgb,w):
    body=older.locate(rgb)
    if body is None or older.colour(rgb)!=0:return older.quiet(w,70)
    y,x=np.where(rgb[300:,:,0]==PAPER[0])
    mask=(rgb[y+300,x]==PAPER).all(1)
    if mask.sum()<320 or np.ptp(x[mask])>32 or np.ptp(y[mask])>32:
        return older.quiet(w,71)
    aim=np.array([x[mask].mean(),300+y[mask].mean()],"f4")
    return net.drive(w,aim,*body)


@torch.no_grad()
def tick(net,rgb,s,age=0,pane=None,route="carry"):
    c=s.core
    w=c.working
    if age or rgb.shape!=(450,800,3)or rgb.dtype!=np.uint8:
        a,w=older.quiet(w,41)
        c=c._replace(working=w,elapsed=c.elapsed+1)
        return a,s._replace(core=c,mode=0,pen=s.pen._replace(failed=5)),None
    edge=older.marker(rgb)and not c.previous
    item=None
    if edge and older.colour(rgb)==0:
        item=older.receive(net,rgb,w.impression,False)
        if item is not None:
            s=read(net,s,item,pane,route)
            pen=net.hand.initial()._replace(memory=w.pen.memory,phase=1)
            entered=older.begin(net,w.speech,item)
            speech=older.collect(net,pane,w.impression,entered,item,w.speech)
            w=older.Live(w.impression,speech,pen,-1,0,0,0,0,0,0)
            c=c._replace(previous=1,arrivals=c.arrivals+1,understood=c.understood+1)
            if s.mode==1:w=net.preview(w)
            c=c._replace(working=w)
        else:
            a,w=older.quiet(w,42)
            c=c._replace(working=w,previous=1,arrivals=c.arrivals+1,elapsed=c.elapsed+1)
            return a,s._replace(core=c,mode=0),None
    if s.mode==1:
        a,c,notice=older.tick(net,rgb,c,pane=pane)
        if notice is not None:item=notice
        v=s.words
        p,q=w.pen,c.working.pen
        if q.index>p.index:
            assert q.index==p.index+1
            v=net.contacts.enter(net.contacts.initial() if q.index==1 else v,q.expected[-1])
        return a,s._replace(core=c,words=v),item
    c=c._replace(previous=int(older.marker(rgb)),elapsed=c.elapsed+1)
    a=ZERO
    if s.mode==2 and not w.issue:
        if picture.active(rgb) or s.sheet:
            a,z=net.paper.tick(rgb,s.pen)
            s=s._replace(sheet=1,pen=z)
        elif older.marker(rgb):
            a,w=select(net,rgb,w)
        else:a,w=older.quiet(w,72)
    else:a,w=older.quiet(w,w.issue)
    return a,s._replace(core=c._replace(working=w)),item


class Source:
    """Allow the inherited SHA verification before reading an embedded bundle."""
    def __init__(self,stream):
        self.stream=stream

    @contextlib.contextmanager
    def open(self,mode):
        assert mode=="rb"
        self.stream.seek(0)
        try:yield self.stream
        finally:self.stream.seek(0)

    def __getattr__(self,name):
        return getattr(self.stream,name)


def unpack(file,receipt):
    if older.parent.b.sha(file)!=receipt["policy"]:raise ValueError("bundle")
    with ZipFile(file)as z:
        assert z.namelist()==["author.npz","words.json","gate.f32","paper.f32"]
        with io.BytesIO(z.read("author.npz"))as entry:
            net,pair,i,_=older.load(Source(entry),receipt["author"],"seal")
        assert i==receipt["seed"]
        for name in z.namelist()[1:]:
            if sha256(z.read(name)).hexdigest()!=receipt["parts"][name]:raise ValueError(name)
        net.contacts=choice.WordField(json.loads(z.read("words.json")))
        net.paper=picture.Pen(np.frombuffer(z.read("paper.f32"),"<f4").copy(),i,"live")
        net.choice=choice.make(i,receipt["kind"]).eval().requires_grad_(False)
        vals=torch.from_numpy(np.frombuffer(z.read("gate.f32"),"<f4").copy())
        assert len(vals)==net.choice.n
        torch.nn.utils.vector_to_parameters(vals,net.choice.parameters())
    return net,pair
