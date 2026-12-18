"""A text field that can swallow or substitute an event after physical delivery.

The visible insertion caret is an ordinary line of light. The app advances
on the actual edge. Neither its position, the fault nor any text is passed
to the network, only the resulting screen and measured physical levels.
"""
from collections import namedtuple

import torch
import contract as io
from mirror import caret
import paper_window as w
from runtime import copy


TICKS=160
MODES=("clean","missing","wrong","late","late_missing","late_wrong","foreign","plain","blind")
Paper=namedtuple("Paper",w.Screen._fields+("kind","alter","when","late","show"))
Desk=namedtuple("Desk",w.Session._fields+("stale","debt"))
EVENTS=w.FIELDS[:12]+("raw","delivered","letter","kind","altered","mistake","back","erased",
    "improper","invalid","order","moved","pressed","refused","wrong","held","late","position",
    "unresolved","active","next_word","level","edge","applied","acted","stale","active_back")
ERASE=io.KEYS.index("Backspace")


def sheet(pad,text,seed,mode,simulate):
    page=pad.image(text,seed,"foreign" if mode=="foreign" else "base")
    n=len(page.font)
    a=1 if mode in ("wrong","late_wrong","blind") else 2 if mode in ("missing","late_missing") else 0
    g=torch.Generator().manual_seed(seed+175009)
    alter=torch.randint(1,65,(n,),generator=g)
    when=(torch.arange(n)+torch.randint(22,(),generator=g))%22
    shuffle=torch.randperm(n,generator=g)
    v=page.font
    return Paper(*page,torch.full_like(v,a),simulate[alter.to(v.device)],when[shuffle].to(v.device),
                 torch.full_like(page.focus,mode.startswith("late")),
                 torch.full_like(page.focus,mode not in ("plain","blind")))


def palette(pad):
    return torch.tensor([0]+[ord(letter)-32 for letter in pad.charset[1:]],device=pad.device)


def begin(net,screen,before=None):
    s=w.initial(net,screen,before)
    return Desk(*s,s.missed.clone(),s.missed.clone())


def observe(pad,screen,state):
    obs,frame,allowed=pad.observe(screen,state)
    stale=state.stale
    visible=(state.t>=screen.reveal)&obs.fresh&screen.show&(state.position<48)
    p=state.position.clamp(0,47)
    j=torch.arange(128,device=p.device)
    corner=128*(72+16*(p//16))+8*(p%16)
    index=corner[:,None]+128*(j//8)+(j%8)
    # The cursor occupies an empty, advancing insertion cell. The body
    # cursor at the bottom of the page is left alone.
    x=frame.flatten(1)
    light=screen.gain[:,None]*caret(p.device).flatten()
    x=x.scatter(1,index,x.gather(1,index)+visible[:,None]*light)
    result=torch.where(stale[:,None,None],state.previous,x.reshape_as(frame))
    changed=obs._replace(pixels=result[:,None].expand(-1,3,-1,-1),
                age=torch.where(stale,.02,obs.age),fresh=obs.fresh&~stale)
    return changed,result,allowed&~stale


def apply(pad,screen,s,levels,allowed,frame,live):
    hardware=s.body.keys
    down=levels[:,:io.K]>hardware[:,:io.K]
    edge=down.any(1)
    slot=down.long().argmax(1)
    back=down[:,ERASE]
    code=pad.layout[levels[:,io.K].long(),slot]
    illegal=levels[:,io.K+1:].bool().any(1)|(edge&~back&(code<0))
    valid=allowed&~illegal
    actual=levels*valid[:,None]
    delivered=edge&~back&valid
    erased=back&valid
    order=edge&((levels[:,io.K]!=hardware[:,io.K])|hardware[:,:io.K].bool().any(1))
    fire=delivered&~s.missed&(s.position==screen.when)
    drop=fire&(screen.kind==2)
    replace=fire&(screen.kind==1)
    changed=torch.where(screen.alter==code,torch.where(code==65,66,65),screen.alter)
    letter=torch.where(replace,changed,code)
    effect=delivered&~drop
    printed=effect&(s.position<48)
    removed=erased&(s.position>0)
    index=(s.position-removed.long()).clamp(0,47)[:,None]
    # Even an unwanted erase visibly removes the preceding cell.
    value=torch.where(printed[:,None],letter[:,None],s.echo.gather(1,index))
    echo=s.echo.scatter(1,index,torch.where(removed[:,None],0,value))
    position=s.position+printed.long()-removed.long()
    debt=(s.debt&~erased)|replace
    body=s.body._replace(displacement=s.body.displacement*0.,buttons=s.body.buttons*0.,keys=actual)
    stale=screen.late&fire
    after=Desk(live,body,echo,position,s.t+1,frame,s.missed|fire,stale,debt)
    status=dict(raw=levels.bool().any(1),delivered=delivered,letter=code,kind=screen.kind,
         altered=letter,mistake=replace|drop,back=back,erased=erased,
         improper=(back&~s.debt)|(edge&~back&s.debt),invalid=illegal,order=order,
         refused=(~valid)&levels.bool().any(1),wrong=(~allowed)&levels.bool().any(1),
         held=actual.bool().any(1),late=stale,position=position,unresolved=debt,
         active=fire,level=levels[:,io.K].bool(),edge=edge,applied=actual.bool().any(1),
         acted=effect,stale=s.stale,active_back=levels[:,ERASE].bool())
    return after,status


def step(net,pad,screen,s):
    obs,frame,allowed=observe(pad,screen,s)
    voltage,live,packet=net.tick(obs,s.live)
    cmd=io.propose(voltage,s.body)
    new,v=apply(pad,screen,s,cmd.keys,allowed,frame,live)
    v.update(moved=cmd.move,pressed=cmd.buttons.bool().any(1)|(cmd.wheel!=0),
             next_word=voltage.text.argmax(1))
    trace=torch.stack([v[k] for k in EVENTS[12:]],1)
    return new,torch.cat((packet.optical[:,-12:],trace),1)


class Roll(w.Loop):
    def __init__(self,net,pad,screen,graph=True):
        self.net=net
        self.pad=pad
        self.screen=io.detach(screen,True)
        self.state=io.detach(begin(net,screen),True)
        self.graph=None
        if screen.frame.is_cuda and graph:
            self.capture()

    def step(self):
        new,row=step(self.net,self.pad,self.screen,self.state)
        copy(self.state,new)
        return row

    @torch.no_grad()
    def run(self,screen,s,n=TICKS):
        copy(self.screen,screen)
        copy(self.state,s)
        out=screen.frame.new_empty(n,len(screen.font),len(EVENTS))
        for j in range(n):
            if self.graph is None:
                row=self.step()
            else:
                self.graph.replay()
                row=self.tape
            out[j].copy_(row)
        return io.detach(self.state,True),out.transpose(0,1)
