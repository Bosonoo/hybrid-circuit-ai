"""Rendered whole-source typing. All destination changes require key edges."""
import torch
from collections import namedtuple
import contract as io
from runtime import copy
import mirror_window as ui
import keyworld


ARMS=("clean","wrong","missing","late_wrong","focus","foreign","stale","faint","courier")
Visible=namedtuple("Visible",ui.Paper._fields+("outage","halt"))


def sheets(device):
    def edge(i,j):
        q=torch.zeros(16,16,device=device)
        q[i:i+11,j:j+9]=1.
        q[i+1:i+10,j+1:j+8]=0.
        return q
    back=edge(1,1)
    back[4:,5:]=0.
    return back+edge(4,5)


def book(pad,cases,origin,mode,start=0,face=-1):
    device=pad.device
    m=len(cases)
    base=keyworld.make(cases,origin,"standard",device,start)
    pos=torch.arange(m,device=device)+start
    light=base.light
    style=base.font
    if mode=="courier" or face>=0:
        style=style*0+(face if face>=0 else 2)
    if mode=="faint":
        light=.065*light.sign()
    amp=light[:,None,None]
    face=base.base[:,None,None].expand(-1,128,128).clone()
    focus=pos.new_full((m,),mode!="foreign",dtype=torch.bool)
    focus_mark=torch.where(focus[:,None,None],pad.caret,pad.cross)
    face[:,:8,:8]+=amp*focus_mark
    face[:,:16,16:32]+=amp*sheets(device)
    # Every character, the final sign and padding are present from the
    # first moment of exposure. No output event advances the source.
    cell=torch.arange(48,device=device)[None]
    ids=torch.nn.functional.pad(base.ink,(0,16))
    sprites=pad.atlas[style[:,None],ids]
    terminal=pad.glyphs[style,65]
    sprites=torch.where((cell==base.length[:,None])[:,:,None,None],terminal[:,None],sprites)
    rows=sprites.reshape(m,3,16,16,8).transpose(2,3).reshape(m,48,128)
    face[:,16:64]+=amp*rows
    g=torch.Generator().manual_seed(origin+start+3331)
    when=(torch.rand(m,generator=g).to(device)*base.length).long()
    alter=torch.randint(95,(m,),generator=g).to(device)
    kind=1 if mode in ("wrong","late_wrong") else 2 if mode=="missing" else 0
    onset=base.start+(base.length*1.2).long()
    outage=onset if mode=="focus" else onset*0+500
    flag=lambda value:torch.full_like(focus,value)
    return Visible(face,base.base,light,style,base.start,flag(False),focus,pos*0-1,pos*0+500,
           pos*0+kind,alter,when,flag(mode=="late_wrong"),flag(True),outage,flag(mode=="stale"))


def observe(pad,screen,state):
    obs,frame,valid=ui.observe(pad,screen,state)
    t=state.t
    lost=(t>=screen.outage)&(t<screen.outage+4)
    # Display the other caret during the focus loss, including while the
    # same letter is supposed to be present. Never change the source.
    cross=screen.background[:,None,None]+screen.gain[:,None,None]*pad.cross
    frame[:,:8,:8]=torch.where(lost[:,None,None],cross,frame[:,:8,:8])
    current=obs._replace(pixels=frame[:,None].expand(-1,3,-1,-1),
                       fresh=obs.fresh&~screen.halt,age=torch.where(screen.halt,.08,obs.age))
    return current,frame,valid&~lost&~screen.halt


FIELDS=("raw","actual","down","back","visible","applied","wanted","replacement","outcome",
        "invalid","wrong","blocked","improper","order","move","press","stale","ending","edge",
        "level","debt","impact","step","active","fired","authorised","lost_focus")


def perform(net,pad,screen,s):
    obs,frame,allowed=observe(pad,screen,s)
    out,live,_=net.tick(obs,s.live)
    cmd=io.propose(out,s.body)
    after,v=ui.apply(pad,screen,s,cmd.keys,allowed,frame,live)
    lost=(s.t>=screen.outage)&(s.t<screen.outage+4)
    tape=torch.stack((v["raw"],v["applied"],v["delivered"],v["back"],
                   v["acted"],v["erased"],v["letter"],v["altered"],v["mistake"],
                   v["invalid"],v["wrong"],v["refused"],v["improper"],v["order"],cmd.move,
                   cmd.buttons.bool().any(1)|(cmd.wheel!=0),~obs.fresh,v["position"],v["edge"],
                   v["level"],v["unresolved"],v["active"],s.position,v["active_back"],
                   v["late"],allowed,lost),1)
    return after,tape.float()


class Roll(ui.Roll):
    def step(self):
        next_state,row=perform(self.net,self.pad,self.screen,self.state)
        copy(self.state,next_state)
        return row


def run(loop,screen,s,n=160):
    copy(loop.screen,screen)
    copy(loop.state,s)
    out=screen.frame.new_empty(n,len(screen.font),len(FIELDS))
    for i in range(n):
        if loop.graph is None:
            row=loop.step()
        else:
            loop.graph.replay()
            row=loop.tape
        out[i].copy_(row)
    return io.detach(loop.state,True),out.transpose(0,1)
