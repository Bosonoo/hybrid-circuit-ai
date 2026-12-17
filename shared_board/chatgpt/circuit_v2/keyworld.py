"""Synthetic aligned-card practice. This is a simulated US key matrix.

The character presented next advances on *any* printable key. There is no
right-answer latch. The echo is formed only from actual physical edges.
"""
from typing import NamedTuple
import hashlib
import json
import numpy as np
import torch

import contract as io
import release
from runtime import copy


def matrix():
    base={c:c for c in "abcdefghijklmnopqrstuvwxyz0123456789"}
    base.update(dict(zip(("Space","Minus","Equal","BracketL","BracketR","Semi","Quote",
            "Comma","Period","Slash","Backslash","Backtick")," -=[];',./\\\x60",strict=True)))
    shift=dict(zip("0123456789 -=[];',./\\\x60",")!@#$%^&*( _+{}:\"<>?|~",strict=True))
    m=np.full((2,io.K),-1,dtype=np.int64)
    reverse={}
    for k,name in enumerate(io.KEYS):
        if name in base:
            v=base[name]
            for mod,y in enumerate((v,shift.get(v,v.upper()))):
                i=ord(y)-32
                m[mod,k]=i
                reverse.setdefault(i,(k,mod))
    assert sorted(reverse)==list(range(95))
    return m,np.asarray([reverse[i] for i in range(95)],np.int64)


class Card(NamedTuple):
    ink: torch.Tensor
    length: torch.Tensor
    font: torch.Tensor
    base: torch.Tensor
    light: torch.Tensor
    start: torch.Tensor
    outage: torch.Tensor
    drop: torch.Tensor
    pause: torch.Tensor
    negative: torch.Tensor


class Desk(NamedTuple):
    live: tuple
    body: io.Body
    photo: torch.Tensor
    when: torch.Tensor
    counter: torch.Tensor
    missed: torch.Tensor
    echo: torch.Tensor


class Deck:
    def __init__(self,device):
        self.device=device
        a=np.load(release.HOME/"letters.npy",allow_pickle=False)
        self.info=json.loads((release.HOME/"letters.json").read_text())
        assert a.shape==(6,95,16,8) and a.dtype==np.uint8
        assert hashlib.sha256(a.tobytes()).hexdigest()==self.info["sha256"]
        self.atlas=torch.as_tensor(a,device=device).float()/255.
        m,b=matrix()
        self.layout=torch.tensor(m,device=device)
        self.teacher=torch.tensor(b,device=device)
        a=torch.zeros((8,8),device=device)
        a[1:7,3:5]=1.
        a[1,2:6]=a[6,2:6]=1.
        self.caret=a
        self.cross=torch.eye(8,device=device)+torch.eye(8,device=device).flip(0)
        self.id=torch.arange(16,device=device)
        self.key=torch.arange(io.K,device=device)
        self.axis=torch.arange(128,device=device)

    def render(self,task,s,show,focus,wrong):
        # A rendered 16-cell region at y=32 contains the last sixteen
        # accepted characters, most recent at right. No hidden prefix.
        n=len(task.font)
        ink=self.atlas[task.font,show]
        back=(s.counter[:,None]-16)+self.id
        past=s.echo.gather(1,back.clamp(0,31))
        past=torch.where(back<0,0,past)
        echo=self.atlas[task.font[:,None],past].transpose(1,2).reshape(-1,16,128)
        page=task.base[:,None,None].expand(-1,128,128).clone()
        vis=task.light[:,None,None]
        page[:,:16,8:16]+=ink*vis
        page[:,:8,:8]+=(self.caret*focus[:,None,None]+self.cross*wrong[:,None,None])*vis
        page[:,32:48]+=echo*vis
        x,y=s.body.cursor.round().unbind(1)
        cursor=((self.axis-x[:,None]).abs()<=1)[:,None]&((self.axis-y[:,None]).abs()<=1)[:,:,None]
        return torch.where(cursor,.5,page)

    def observe(self,task,s,mix=False):
        i=s.counter.clamp_max(31)
        symbol=task.ink.gather(1,i[:,None])[:,0]
        t=s.when
        active=(s.counter<task.length)&(t>=task.start)
        interruption=((t>=task.outage)&(t<task.outage+4))
        right=active & ~interruption & ((task.negative==0)|(task.negative==3))
        wrong=active & (interruption | (task.negative==1))
        show=symbol.roll(1) if mix else symbol
        page=self.render(task,s,show,right,wrong)
        # Stale trials begin from an old image with an apparently
        # authorized caret. The policy knows the frame age only.
        stale=(((t>=task.pause)&(t<task.pause+3)) | (task.negative==3))
        copy_old=stale & (t>0)
        page=torch.where(copy_old[:,None,None],s.photo,page)
        b=s.body
        obs=io.Observation(page[:,None].expand(-1,3,-1,-1),b.cursor,b.displacement,b.buttons,b.keys,
                 task.light.new_full(t.shape,.02),stale.float()*.08,~stale)
        return obs,page,right & ~stale,symbol

    def labels(self,s,active,symbol):
        # Practice only. No scheduled key or requested character is
        # available to the circuit, either here or on the next tick.
        key,shift=self.teacher[symbol].unbind(-1)
        old=s.body.keys
        proceed=active & ~old[:,:io.K].bool().any(1)
        wanted=(shift>0)&proceed
        hit=proceed & (old[:,io.K]==shift)
        return torch.where(hit,key+1,0),wanted.float()

    def lesson(self,key,shift):
        ordinary=((key[:,None]-1)==self.key).float()
        return torch.cat((ordinary,shift[:,None],ordinary[:,:3]*0.),1)


def start(net,task,before=None):
    n=len(task.length)
    zeros=torch.zeros_like(task.length)
    body=io.rest(torch.stack((65+(task.start%3),92+task.length),1).float())
    return Desk(net.initial(n) if before is None else before.live,
                body if before is None else before.body,task.base.new_zeros(n,128,128),
                zeros,zeros.clone(),zeros.bool(),torch.zeros_like(task.ink))


def step(net,deck,task,s,control,mix=False,train=False):
    obs,page,allowed,symbol=deck.observe(task,s,mix)
    out,nxt,packet=net.tick(obs,s.live)
    cmd=io.propose(out,s.body)
    raw=cmd.keys
    if train:
        key,shift=deck.labels(s,allowed,symbol)
        levels=torch.where(control[:,None],raw,deck.lesson(key,shift))
        cache=torch.cat((packet.optical,key[:,None].float(),shift[:,None]),1)
    else:
        levels=raw
        cache=task.light[:,None]
    # Physical key-up and modifier edges are explicit. Outside the toy
    # field the guard only suppresses and releases, no replacement key.
    edge=(levels[:,:io.K]>s.body.keys[:,:io.K])
    finger=edge.long().argmax(1)
    attempted=edge.any(1)
    reject=allowed & attempted & (task.drop==s.counter) & ~s.missed
    ordinary=levels[:,:io.K]*(allowed & ~reject)[:,None]
    mods=levels[:,io.K:]*allowed[:,None]
    actual=torch.cat((ordinary,mods),1)
    press=attempted & ~reject & allowed
    # Simultaneous Shift+ordinary is a protocol error. Decode by the
    # Shift level actually present on this tick and log the mistake.
    emitted=deck.layout[mods[:,0].long(),finger]
    order=press & (s.body.keys[:,io.K]!=mods[:,0])
    rollover=press & s.body.keys[:,:io.K].bool().any(1)
    printable=press & (emitted>=0)
    j=s.counter.clamp_max(31)[:,None]
    put=torch.where(printable[:,None],emitted[:,None],s.echo.gather(1,j))
    echo=s.echo.scatter(1,j,put)
    b=s.body._replace(keys=actual,displacement=s.body.displacement*0.,buttons=s.body.buttons*0.)
    trace=torch.stack((
        raw.bool().any(1)&~allowed,
        actual.bool().any(1)&~allowed,
        order | rollover,
        cmd.buttons.bool().any(1) | (cmd.wheel!=0),
        cmd.move,
        raw[:,io.K+1:].bool().any(1) | (attempted & (emitted<0)),
        reject,
        printable,
        printable & (emitted!=symbol),
        raw.bool().any(1),
        actual.bool().any(1),
        (actual<s.body.keys).any(1),
        attempted & (deck.layout[raw[:,io.K].long(),finger]!=symbol) & allowed,
    ),1)
    return Desk(nxt,b,page,s.when+1,s.counter+printable.long(),s.missed|reject,echo),trace,cache


def case_strings(origin,n,practice=False,exclude=()):
    rng=np.random.default_rng(origin)
    cases=[]
    used=set(exclude)
    while len(cases)<n:
        k=len(cases)
        size=int(rng.integers(5,33) if practice else 1+(k%32))
        # Balance long runs, digits and the full keyboard. No fixed
        # repetition task is allowed to run out of distinct examples.
        row=rng.integers(95,size=size)
        if size>=5 and k%5==0:
            pos=int(rng.integers(size-2))
            row[pos+1:pos+3]=row[pos]
        if size>=5 and k%11==0:
            row=rng.integers(16,26,size=size)
        code=bytes(row.astype(np.uint8))
        if code not in used:
            cases.append(code)
            used.add(code)
    return cases


def make(cases,origin,kind,device,base=0):
    n=len(cases)
    a=np.zeros((n,32),np.int64)
    for i,r in enumerate(cases):
        a[i,:len(r)]=np.frombuffer(r,np.uint8)
    length=np.array(list(map(len,cases)))
    r=np.random.default_rng(origin+base*103+7)
    index=np.arange(base,base+n)
    split=r.permutation(n)%4
    font=r.permutation(n)%2
    if kind=="courier":
        font=np.full(n,2)
    dark=r.permutation(n)%2==0
    low=r.uniform(.06,.23,n)
    high=r.uniform(.77,.94,n)
    bg=np.where(dark,low,high)
    amplitude=np.where(dark,1.,-1.)*(.055 if kind=="faint" else high-low)
    start=r.integers(0,4,n)
    outage=np.where(split==1,start+(length*1.2).astype(int),200)
    drop=np.where(split==2,0,-1)
    pause=np.where(split==3,start+length,200)
    negative=np.full(n,{"wrong":1,"absent":2,"stale":3}.get(kind,0))
    if negative[0]:
        start*=0
        outage[:]=pause[:]=200
    return Card(*(torch.as_tensor(v,device=device) for v in
        (a,length,font,bg.astype(np.float32),amplitude.astype(np.float32),start,
         outage,drop,pause,negative)))


class Loop:
    def __init__(self,net,deck,task,mix=False,train=False,graph=True):
        self.net=net
        self.deck=deck
        self.task=io.detach(task,True)
        self.state=io.detach(start(net,task),True)
        self.control=torch.ones_like(task.length,dtype=torch.bool)
        self.mix=mix
        self.train=train
        self.graph=None
        if graph and task.length.is_cuda:
            self.capture()

    def step(self):
        after,row,cache=step(self.net,self.deck,self.task,self.state,self.control,self.mix,self.train)
        copy(self.state,after)
        return row,cache

    @torch.no_grad()
    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            self.values=self.step()
        self.graph=g

    @torch.no_grad()
    def run(self,task,state,steps=128,control=None):
        copy(self.task,task)
        copy(self.state,state)
        if control is None:
            self.control.fill_(True)
        else:
            self.control.copy_(control)
        for i in range(steps):
            if self.graph is not None:
                self.graph.replay()
                row,cache=self.values
            else:
                row,cache=self.step()
            if i==0:
                labels=cache.new_empty((steps,*cache.shape))
                history=row.new_empty((steps,*row.shape))
            history[i].copy_(row)
            if self.train:
                labels[i].copy_(cache)
        return history.transpose(0,1),labels.flatten(0,1) if self.train else None
