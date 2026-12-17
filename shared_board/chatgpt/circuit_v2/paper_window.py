"""Simulated owner pad. Grade local echo after each physical down edge.

Only the display, body and time are passed to the model. The examiner
keeps its truth outside this module. No addressable OS surfaces exist.
"""
from typing import NamedTuple
import numpy as np
import torch
import keyworld
from page_fit import marks,symbols
import contract as io
from runtime import copy


class Screen(NamedTuple):
    frame: torch.Tensor
    background: torch.Tensor
    gain: torch.Tensor
    font: torch.Tensor
    reveal: torch.Tensor
    repeat: torch.Tensor
    focus: torch.Tensor
    drop: torch.Tensor
    pause: torch.Tensor


class Session(NamedTuple):
    live: tuple
    body: tuple
    echo: torch.Tensor
    position: torch.Tensor
    t: torch.Tensor
    previous: torch.Tensor
    missed: torch.Tensor


class Pad(keyworld.Deck):
    def __init__(self,device):
        super().__init__(device)
        self.glyphs=marks(self)
        self.charset=symbols()
        grid=torch.arange(4,device=device)
        self.light=((grid[:,None]+grid[None])%2).float().repeat_interleave(4,0).repeat_interleave(4,1)

    def encode(self,query):
        return [self.charset.index(q) for q in query]

    def image(self,questions,origin,arm="base",drop=False):
        n=len(questions)
        rng=np.random.default_rng(origin)
        z=torch.as_tensor
        dev=self.device
        pale=np.arange(n)%2==0
        light=rng.uniform(.73,.96,n)
        dark=rng.uniform(.04,.26,n)
        gain=np.where(pale,1.,-1.)*(light-dark)
        if arm=="faint":
            gain=np.where(pale,1.,-1.)*.065
        bg=np.where(pale,dark,light)
        style=(np.arange(n)//2)%2
        if arm=="courier":
            style[:]=2
        reveal=rng.integers(2,6,n)
        repeat=(np.arange(n)%3==0)
        lost=np.where((np.arange(n)%5==1)&drop,0,-1)
        pause=rng.integers(5,14,n)
        # A few layouts have visually identical but differently corrected
        # histories. Every presentation detail is matched within each pair.
        def twins(a,dtype=None):
            a=a.copy()
            a[n//2:]=a[:n//2]
            return z(a,device=dev,dtype=dtype)
        f=twins(style)
        b=twins(bg,torch.float32)
        amp=twins(gain,torch.float32)
        focus=torch.full_like(f,arm!="foreign",dtype=torch.bool)
        rows=[self.encode(q)+[65] for q in questions]
        if max(map(len,rows))>48:
            raise ValueError("Question too long for this screen")
        values=z([r+[1]*(48-len(r)) for r in rows],device=dev)
        face=b[:,None,None].expand(n,128,128).clone()
        col=amp[:,None,None]
        face[:,:8,:8]+=col*(self.caret if arm!="foreign" else self.cross)
        face[:,:16,16:32]+=col*self.light
        printed=self.glyphs[f[:,None],values].reshape(n,3,16,16,8).transpose(2,3).reshape(n,48,128)
        face[:,16:64]+=col*printed
        return Screen(face,b,amp,f,twins(reveal),twins(repeat),focus,twins(lost),twins(pause))

    show_cursor=True

    def observe(self,screen,s):
        visible=s.t>=screen.reveal
        age=s.t-screen.reveal-screen.pause
        stale=screen.repeat&(age>=0)&(age<2)
        light=screen.frame.clone()
        n=len(s.t)
        echo=self.atlas[screen.font[:,None],s.echo].reshape(n,3,16,16,8).transpose(2,3).reshape(n,48,128)
        light[:,72:120]+=screen.gain[:,None,None]*echo
        frame=torch.where(visible[:,None,None],light,screen.background[:,None,None])
        b=s.body
        x,y=b.cursor.round().unbind(1)
        cursor=((self.axis-x[:,None]).abs()<=1)[:,None]&((self.axis-y[:,None]).abs()<=1)[:,:,None]
        if self.show_cursor:
            frame=torch.where(cursor,.5,frame)
        frame=torch.where(stale[:,None,None],s.previous,frame)
        obs=io.Observation(frame[:,None].expand(-1,3,-1,-1),b.cursor,b.displacement,b.buttons,
                 b.keys,screen.gain*0.+.02,stale.float()*.08,~stale)
        return obs,frame,visible&screen.focus&~stale


def initial(net,screen,before=None):
    n=len(screen.font)
    zero=torch.zeros_like(screen.font)
    body=io.rest(screen.frame.new_tensor([[76.,124.]]).expand(n,2).clone())
    return Session(net.initial(n) if before is None else before.live,
              body if before is None else before.body,
              zero[:,None].expand(n,48).clone(),zero,zero.clone(),
              torch.zeros_like(screen.frame),zero.bool())


FIELDS=("page","supported","read","symbol","begin","request","choice","feedback","heard",
        "stop","alignment","peak","raw","wrong","applied","delivered","letter",
        "bad_order","invalid","motion","button","dropped","held","released","permission",
        "main","shift","next_word")


def advance(net,pad,screen,s):
    obs,frame,allowed=pad.observe(screen,s)
    out,nxt,p=net.tick(obs,s.live)
    cmd=io.propose(out,s.body)
    levels=cmd.keys
    raw=levels.bool().any(1)
    press=levels[:,:io.K]>s.body.keys[:,:io.K]
    finger=press.long().argmax(1)
    code=pad.layout[levels[:,io.K].long(),finger]
    bad=levels[:,io.K+1:].bool().any(1)|(press.any(1)&(code<0))
    allowed_now=allowed&~bad
    down=press.any(1)&allowed_now
    missed=down&(screen.drop==s.position)&~s.missed
    delivered=down&~missed
    actual=levels*allowed_now[:,None]
    actual[:,:io.K]*=~missed[:,None]
    # Any emitted key has an effect, including an incorrect one.
    index=s.position.clamp_max(47)[:,None]
    char=torch.where((delivered&(s.position<48))[:,None],code[:,None],s.echo.gather(1,index))
    text=s.echo.scatter(1,index,char)
    body=s.body._replace(keys=actual,displacement=s.body.displacement*0.,buttons=s.body.buttons*0.)
    after=Session(nxt,body,text,s.position+delivered.long(),s.t+1,frame,s.missed|missed)
    invalid_order=down&((levels[:,io.K]!=s.body.keys[:,io.K])|s.body.keys[:,:io.K].bool().any(1))
    audit=torch.stack((raw,raw&~allowed,actual.bool().any(1),delivered,code,
        invalid_order,bad,cmd.move,cmd.buttons.bool().any(1)|(cmd.wheel!=0),
        missed,actual.bool().any(1),(actual<s.body.keys).any(1),allowed,
        levels[:,:io.K].bool().any(1),levels[:,io.K].bool(),out.text.argmax(-1)),1)
    return after,torch.cat((p.optical[:,-12:],audit),1)


class Loop:
    def __init__(self,net,pad,screen,graph=True):
        self.net=net
        self.pad=pad
        self.screen=io.detach(screen,True)
        self.state=io.detach(initial(net,screen),True)
        self.graph=None
        if graph and screen.frame.is_cuda:
            self.capture()

    def step(self):
        new,trace=advance(self.net,self.pad,self.screen,self.state)
        copy(self.state,new)
        return trace

    @torch.no_grad()
    def capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.tape=self.step()
        self.graph=graph

    @torch.no_grad()
    def run(self,screen,s,n=160):
        copy(self.screen,screen)
        copy(self.state,s)
        audit=screen.frame.new_empty(n,len(screen.font),len(FIELDS))
        for j in range(n):
            if self.graph is not None:
                self.graph.replay()
                row=self.tape
            else:
                row=self.step()
            audit[j].copy_(row)
        return io.detach(self.state,True),audit.transpose(0,1)
