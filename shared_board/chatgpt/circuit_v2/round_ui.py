"""Delivery, travel and telemetry in the 1280 by 720 return test.

Only the badge strip's two keyboard actions can change the simulated
focus. There is no motion correction. The window veto can block contact
and release. A blocked or unverified attempt is always a failure.
"""
import torch

import canvas_scene as desktop
import checkpoint as ck
from content import END
import contract as io
import desk_ui
from dial import TAB,ENTER
import dial_world as field
from mail_hand import BOTTOM
import mail_ui
import mini_windows as old
import pause_ui as app
import room_world as room
from room_test import take,stack
from runtime import copy


def reverse(deck):
    aim=torch.where(deck.aim<0,-1,3-deck.aim)
    return deck._replace(tiles=deck.tiles.flip(1),aim=aim)


def light(board,st,deck,course,glass):
    body=desktop.flattened(st,glass)
    tile=room.artwork(board,st)
    tray=field.paint(deck,course.focus)
    local=torch.cat((tile[:,:,:BOTTOM],tray),2)
    image=room.screen(local,glass,body.body)
    b=body.body
    age=st.ticks.float()*0.
    return io.Observation(image,b.cursor,b.displacement,b.buttons,b.keys,age+.02,age,age<1.)


def check(net,board,st,deck,course,glass):
    changed=deck._replace(aim=(deck.aim+1)%4,start=(deck.start+1)%4)
    other=board._replace(locations=board.locations.flip(2),identity=board.identity.roll(1,2),
               paint=board.paint.flip(1),delay=board.delay+31,fault=~board.fault,
               second_fault=~board.second_fault,ribbon=board.ribbon.flip(1))
    a=light(board,st,deck,course,glass)
    b=light(other,st,changed,course,glass)
    assert a.pixels.shape==(len(st.ticks),3,720,1280)
    assert ck.differences(a,b)==0.
    gap=ck.differences(net.tick(a,st.live),net.tick(b,st.live))
    assert gap==0.
    return gap


def allowed(keys):
    idx=torch.arange(keys.size(1),device=keys.device)
    return keys*((idx==TAB)|(idx==ENTER))*(keys.sum(1,keepdim=True)<=1.)


def advance(net,board,st,deck,course,closed,drop,glass):
    obs=light(board,st,deck,course,glass)
    voltage,live,_=net.tick(obs,st.live)
    body=desktop.flattened(st,glass).body
    raw=io.propose(voltage,body)
    # Unrelated keys, pressure, movements and wheel events are all scored.
    # The test application recognises a Tab edge and an Enter edge, never
    # routing around a wrong choice, duplicate or missed press.
    keys=raw.keys
    incoming=keys.bool().any(1)
    edge=keys>course.keys
    next_course=field.action(course,allowed(keys),drop)
    applied=next_course.keys
    delivered=applied>course.keys
    held=applied.bool().any(1)
    other=keys.sum(1)>(keys[:,ENTER]+keys[:,TAB])
    other_device=raw.buttons[:,2:].bool().any(1)|(raw.wheel!=0)
    # room.move applies the same physical window veto as the wide prefix.
    # The simulated tray handles ordinary keys with a distinct type check.
    moved,inside,blocked=room.move(body,raw._replace(keys=keys*0.),glass)
    physical=moved._replace(cursor=moved.cursor-glass.place,keys=applied)
    state,effect,drawing=desktop.transact(board,st,live,physical)
    before=body.buttons[:,:2].bool().any(1)
    pushed=raw.buttons[:,:2].bool().any(1)
    touched=physical.buttons[:,:2].bool().any(1)
    lens=live.lens
    seen=(lens[:,:2]==glass.place).all(1)&(lens[:,2]==16)&(lens[:,5]>.5)
    off=(pushed|incoming)&~seen
    blocked=blocked|other|(keys!=allowed(keys)).any(1)
    other_device=other_device|blocked|off
    stats=torch.stack((~closed,seen,pushed,touched,pushed&~before,touched&~before,
              blocked,off,pushed&~inside,raw.move,other|other_device,before&~touched),1)
    stats=stats&~closed[:,None]
    evidence=live.slow.flatten(1)[:,END:END+8]
    on=desk_ui.view(st)
    toolbar=(state.body.cursor[:,1]<16.)|(st.anchor>=10)
    surface=torch.where((on==old.SHEET)&toolbar,app.RIBBON,on)
    # The inherited ink grader gets the unchanged motion and all forbidden
    # device events. The new interface separately records every focus key.
    cmd=app.Events(surface,touched,other_device|other,state.body.cursor,
              drawing,st.body.displacement.norm(dim=1),effect,state.body.buttons[:,:2].amax(1)>.5,
              live.retina.centre,live.retina.strength,voltage.pressure[:,0],evidence,
              state.canvas.flatten(1).sum(1),raw.move,raw.velocity,state.side,voltage.pressure[:,1],
              state.colour,state.second,state.chosen)
    occupied=st.body.buttons.bool().any(1)|raw.buttons.bool().any(1)|raw.move
    detail=torch.stack((~closed,edge[:,TAB],edge[:,ENTER],other|other_device,incoming,
             delivered.any(1),(applied<course.keys).any(1),next_course.misses>course.misses,
             course.focus,(keys.bool()&course.keys.bool()).any(1),st.live.pause.report[:,0]>.5,
             st.live.pause.used[:,0]>.5,obs.fresh,held,keys.sum(1)>1,edge.any(1),occupied),1)
    # End an app session when the selected destination has really received
    # Enter plus release. Remaining time is padding, with no live transition.
    after=app.choose(closed,st,state)
    result=app.choose(closed,course,next_course)
    finish=closed|((result.chosen>=0)&~held)
    tail=app.Events(*(torch.zeros_like(v) for v in cmd))
    tail=tail._replace(window=on,after=st.body.cursor,effect=-torch.ones_like(effect),
              colour=st.colour,second=st.second,charged=st.chosen,ink=st.canvas.flatten(1).sum(1))
    log=app.choose(closed,tail,cmd)
    return after,result,finish,log,detail*(~closed[:,None]),stats


class FullLoop(mail_ui.MailLoop):
    def __init__(self,net,board,st,deck,drop,glass):
        self.glass=glass
        self.meter=st.ticks.new_zeros(len(st.ticks),len(desktop.FIELDS))
        super().__init__(net,board,st,deck,drop)

    def step(self):
        new,d,closed,record,keys,counts=advance(self.net,self.b,self.s,self.deck,self.course,
                                                    self.closed,self.drop,self.glass)
        self.meter.add_(counts)
        copy(self.s,new)
        copy(self.course,d)
        self.closed.copy_(closed)
        return record,keys

    def run_batch(self,board,entry,deck,drop,steps):
        copy(self.deck,deck)
        self.drop.copy_(drop)
        self.meter.zero_()
        result=self.visit(board,entry,steps)
        totals=[dict(zip(desktop.FIELDS,q,strict=True)) for q in self.meter.cpu().tolist()]
        return result,totals


@torch.no_grad()
def visit(net,stage,board,entry,pack,drop,steps):
    n=len(entry.ticks)
    group=desktop.BATCH
    assert n%group==0
    batch=None
    logs=[]
    audit=[]
    gap=0.
    for j in range(0,n,group):
        stage.slice(j)
        part=slice(j,j+group)
        b,e,deck=map(lambda value:take(value,part),(board,entry,pack))
        glass=stage.hand
        if batch is None:
            batch=FullLoop(net,b,e,io.detach(deck,True),drop[part].clone(),glass)
        gap=max(gap,check(net,b,e,deck,field.reset(deck),glass))
        data,totals=batch.run_batch(b,e,deck,drop[part],steps)
        gap=max(gap,check(net,b,data[0],deck,data[1],glass))
        logs.append(data)
        audit.extend(totals)
    state,choice,events,details=map(stack,zip(*logs,strict=True))
    return state,choice,events,details,audit,gap
