"""Score the live key proposals, visible rim and actual workspace transitions."""
from typing import NamedTuple
import torch

import contract as io
from dial import TAB,ENTER,ROW,SIDE
import dial_world as ui
import paper_window as page
from runtime import copy


FRAMES=96
EXTRA=("tab","enter","illegal","stale","active","rim","accepted_tab","accepted_enter",
       "dropped","repeat","foreign","start","release","blocked")


class Live(NamedTuple):
    owner:page.Session
    course:ui.Course
    light:torch.Tensor
    closed:torch.Tensor


def initial(s,deck):
    return Live(s,ui.reset(deck),deck.tiles.new_zeros(len(s.t),3,SIDE,128),torch.zeros_like(s.t).bool())


def apply_tensors(f,*values):
    a=values[0]
    if torch.is_tensor(a):
        return f(*values)
    if a is None:
        assert all(v is None for v in values)
        return None
    assert isinstance(a,tuple)
    return type(a)(*(apply_tensors(f,*vs) for vs in zip(*values,strict=True)))


def observe(pad,deck,screen,live):
    s,course,last,_=live
    if hasattr(pad,"stage"):
        import room_world
        stage=pad.stage
        body=stage.physical(s.body)
        window=s._replace(body=body._replace(cursor=body.cursor-stage.lights.place))
        obs,frame,allowed=page.Pad.observe(pad,screen,window)
    else:
        obs,frame,allowed=pad.observe(screen,s)
    lit=s.t>=screen.reveal
    raw=ui.paint(deck,course.focus)
    strip=torch.where(lit[:,None,None,None],raw,obs.pixels[:,:,ROW:ROW+SIDE])
    strip=torch.where(obs.fresh[:,None,None,None],strip,last)
    px=obs.pixels.clone()
    px[:,:,ROW:ROW+SIDE]=strip
    if hasattr(pad,"stage"):
        px=room_world.screen(px,stage.lights,body)
        obs=obs._replace(cursor=body.cursor)
    return obs._replace(pixels=px),allowed,frame,strip


def advance(net,pad,deck,screen,live,drop,view=observe):
    s,course,last,closed=live
    obs,allowed,frame,strip=view(pad,deck,screen,live)
    voltage,new,p=net.tick(obs,s.live)
    cmd=io.propose(voltage,s.body)
    keys=cmd.keys
    raw=keys.bool().any(1)
    down=keys>course.keys
    foreign=keys.sum(1)>(keys[:,TAB]+keys[:,ENTER])
    bad=foreign|cmd.move|cmd.buttons.bool().any(1)|(cmd.wheel!=0)
    blocked=raw&(~allowed|foreign)
    physical=keys*(allowed&~foreign)[:,None]
    following=ui.action(course,physical,drop)
    delivered=following.keys>course.keys
    direct=following.keys.bool().any(1)
    omitted=following.misses>course.misses
    released=(course.keys>following.keys).any(1)
    repeated=(keys.bool()&course.keys.bool()).any(1)
    body=s.body._replace(keys=following.keys,displacement=s.body.displacement*0.,buttons=s.body.buttons*0.)
    owner=s._replace(live=new,body=body,t=s.t+1,previous=frame)
    end=(following.chosen>=0)&~direct
    after=Live(owner,following,strip,end)
    # A history reaches its own terminal edge at key-up after Enter.
    # Longer neighbours in the tensor batch do not supply extra ticks.
    def keep(a,b):
        return torch.where(closed.reshape((len(closed),)+(1,)*(a.ndim-1)),a,b)
    result=apply_tensors(keep,live,after)
    audit=frame.new_zeros(len(s.t),len(page.FIELDS))
    audit[:,:12]=p.optical[:,-12:]
    for field,value in (("raw",raw),("applied",direct),("motion",cmd.move),
                ("button",cmd.buttons.bool().any(1)|(cmd.wheel!=0)),("permission",allowed)):
        audit[:,page.FIELDS.index(field)]=value
    data=torch.stack((down[:,TAB],down[:,ENTER],bad,~obs.fresh,~closed,course.focus,
        delivered[:,TAB],delivered[:,ENTER],omitted,repeated,foreign,raw,released,blocked),1)
    return result,torch.cat((audit,data),1)*(~closed[:,None])


class Show(page.Loop):
    def __init__(self,net,pad,screen,deck,drop):
        self.net=net
        self.pad=pad
        self.screen=io.detach(screen,True)
        self.deck=io.detach(deck,True)
        self.drop=drop
        self.state=initial(page.initial(net,screen),deck)
        self.graph=None
        if screen.frame.is_cuda:
            self.capture()

    def step(self):
        after,z=advance(self.net,self.pad,self.deck,self.screen,self.state,self.drop)
        copy(self.state,after)
        return z

    @torch.no_grad()
    def visit(self,initial_state):
        copy(self.state,initial_state)
        rows=[]
        for _ in range(FRAMES):
            if self.graph is None:
                z=self.step()
            else:
                self.graph.replay()
                z=self.tape
            rows.append(z.clone())
        tape=torch.stack(rows,1)
        return io.detach(self.state,True),tape[:,:,:len(page.FIELDS)],tape[:,:,len(page.FIELDS):]


def events(tape,details,end,deck):
    before=deck.start.tolist()
    wanted=deck.aim.tolist()
    chosen=end.course.chosen.tolist()
    pending=end.course.keys.any(1).tolist()
    rows=[]
    for j,(sequence,raw) in enumerate(zip(tape.cpu(),details.cpu(),strict=True)):
        columns=dict(zip(EXTRA,raw.T,strict=True))
        stops=sequence[:,page.FIELDS.index("begin")].cumsum(0)
        early=bool(((stops<.5)&columns["start"].bool()).any())
        stale=bool((columns["stale"].bool()&columns["start"].bool()).any())
        keys=[]
        for t in columns["start"].nonzero().flatten().tolist():
            k="Tab" if columns["tab"][t] else "Enter" if columns["enter"][t] else "other"
            keys.append(dict(t=t,key=k,focus=int(columns["rim"][t]),drop=bool(columns["dropped"][t]),
                        blocked=bool(columns["blocked"][t])))
        rows.append(dict(id=j,ticks=int(columns["active"].sum()),before=before[j],desired=wanted[j],
                chosen=chosen[j],selected=chosen[j]==wanted[j],wrong=chosen[j]>=0 and chosen[j]!=wanted[j],
                early=early,stale=stale,held=pending[j],levels=int(columns["start"].sum()),
                actual=int(columns["accepted_tab"].sum()+columns["accepted_enter"].sum()),
                lifts=int(columns["release"].sum()),foreign=int(columns["foreign"].sum()),
                blocked=int(columns["blocked"].sum()),other=int(columns["illegal"].sum()),
                repeat=int(columns["repeat"].sum()),keys=keys))
    return rows
