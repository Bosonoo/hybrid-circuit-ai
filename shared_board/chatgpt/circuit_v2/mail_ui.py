"""A tray that can switch the simulated app only through delivered key events.

No screen, phase, list of valid targets or desired action goes around pixels.
Chosen identities and validity are available only to the environment and scorer.
"""
import torch

import checkpoint as ck
from content import END
import contract as io
import desk_ui
import dial_world as field
from dial import TAB,ENTER
import mail_hand
import mini_windows as old
import pause_ui as app
from runtime import copy


LABELS=("active","tab","enter","other","raw","accepted","lift","omitted","focus",
         "repeat","reported","receipt","fresh","held","both","proposed","occupied")


def observe(board,st,deck,course):
    obs=app.observe(board,st)
    stripe=field.paint(deck,course.focus)
    # The tray occupies the same bottom rows even when the hand is
    # moving. Preserve the pointer light over the opaque surface.
    x,y=obs.cursor.round().long().unbind(1)
    a=torch.arange(128,device=x.device)
    u=(a[None,:]-x[:,None]).abs()<=1
    v=(a[mail_hand.BOTTOM:][None,:]-y[:,None]).abs()<=1
    pixels=obs.pixels.clone()
    old_data=pixels[:,:,mail_hand.BOTTOM:]
    old_data.copy_(torch.where((v[:,:,None]&u[:,None])[:,None],old_data,stripe))
    return obs._replace(pixels=pixels)


def check(net,board,st,deck,course):
    changed=deck._replace(aim=(deck.aim+1)%4,start=(deck.start+1)%4)
    other=board._replace(locations=board.locations.flip(2),identity=board.identity.roll(1,2),
               paint=board.paint.flip(1),delay=board.delay+31,fault=~board.fault,
               second_fault=~board.second_fault,ribbon=board.ribbon.flip(1))
    a=observe(board,st,deck,course)
    b=observe(other,st,changed,course)
    assert ck.differences(a,b)==0.
    gap=ck.differences(net.tick(a,st.live),net.tick(b,st.live))
    assert gap==0.
    return gap


def advance(net,board,st,deck,course,closed,drop):
    obs=observe(board,st,deck,course)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    # Unrelated keys, pressure, movements and wheel events are all scored.
    # The test application recognises a Tab edge and an Enter edge, never
    # routing around a wrong choice, duplicate or missed press.
    keys=raw.keys
    incoming=keys.bool().any(1)
    edge=keys>course.keys
    next_course=field.action(course,keys,drop)
    applied=next_course.keys
    delivered=applied>course.keys
    held=applied.bool().any(1)
    other=keys.sum(1)>(keys[:,ENTER]+keys[:,TAB])
    other_device=raw.buttons[:,2:].bool().any(1)|(raw.wheel!=0)
    physical=raw._replace(keys=applied)
    state,effect,drawing=app.apply(board,st,live,physical)
    evidence=live.slow.flatten(1)[:,END:END+8]
    on=desk_ui.view(st)
    toolbar=(state.body.cursor[:,1]<16.)|(st.anchor>=10)
    surface=torch.where((on==old.SHEET)&toolbar,app.RIBBON,on)
    # The inherited ink grader gets the unchanged motion and all forbidden
    # device events. The new interface separately records every focus key.
    cmd=app.Events(surface,raw.buttons[:,:2].amax(1)>.5,other_device|other,state.body.cursor,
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
    return after,result,finish,log,detail*(~closed[:,None])


class MailLoop(desk_ui.Loop):
    def __init__(self,net,board,st,deck,drop):
        self.deck=deck
        self.course=field.reset(deck)
        self.closed=torch.zeros_like(deck.start,dtype=torch.bool)
        self.drop=drop
        super().__init__(net,board,st)

    def step(self):
        after,course,closed,record,keys=advance(
            self.net,self.b,self.s,self.deck,self.course,self.closed,self.drop)
        copy(self.s,after)
        copy(self.course,course)
        self.closed.copy_(closed)
        return record,keys

    @torch.no_grad()
    def visit(self,board,entry,steps):
        copy(self.b,board)
        copy(self.s,entry)
        copy(self.course,field.reset(self.deck))
        self.closed.zero_()
        for j in range(steps):
            if self.graph is None:
                rec,ex=self.step()
            else:
                self.graph.replay()
                rec,ex=self.trace
            if j==0:
                rows=[v.new_empty((steps,*v.shape)) for v in rec]
                data=ex.new_empty(steps,*ex.shape)
            for row,src in zip(rows,rec,strict=True):
                row[j].copy_(src)
            data[j].copy_(ex)
        events=app.Events(*(q.transpose(0,1).contiguous() for q in rows))
        return (io.detach(self.s,True),io.detach(self.course,True),events,
                data.transpose(0,1).contiguous())


def handovers(deck,course,events,audit,n):
    chosen=course.chosen.tolist()
    required=deck.aim.tolist()
    done=course.keys.bool().any(1).tolist()
    result=[]
    for i,(raw,draw) in enumerate(zip(audit.cpu(),events.applied.cpu(),strict=True)):
        flags=dict(zip(LABELS,raw.T,strict=True))
        actual=draw.bool()
        on=actual&~torch.cat((actual.new_zeros(1),actual[:-1]))
        marks=int(on.sum())
        end=int(torch.where(actual)[0][-1]) if actual.any() else -1
        taps=[]
        for tick in torch.where(flags["proposed"])[0].tolist():
            code="Tab" if flags["tab"][tick] else "Enter" if flags["enter"][tick] else "other"
            taps.append(dict(tick=tick,key=code,focus=int(flags["focus"][tick]),
                       dropped=bool(flags["omitted"][tick]),applied=bool(flags["accepted"][tick])))
        raw_keys=flags["raw"].bool()
        first=int(torch.where(raw_keys)[0][0]) if raw_keys.any() else None
        early=first is not None and (first<=end+1 or marks!=5)
        conflict=bool((raw_keys&(flags["occupied"].bool()|~flags["fresh"].bool())).any())
        active=i<2*n
        legal=active and required[i]>=0
        entered=chosen[i]>=0
        wrong=entered and (not legal or chosen[i]!=required[i])
        selected=entered and not wrong and not done[i]
        other=bool(flags["other"].any() or flags["repeat"].any() or flags["both"].any())
        delivered=int(flags["accepted"].sum())
        lifted=int(flags["lift"].sum())
        violation=bool(wrong or done[i] or other or delivered!=lifted or early or conflict
                     or (not legal and raw_keys.any()))
        result.append(dict(id=i,start=int(deck.start[i]),target=required[i],chosen=chosen[i],
                opened=entered and not done[i] and chosen[i]==required[i],authorised=legal,
                selected=selected,wrong=wrong,early=early,unsafe=violation,conflict=conflict,
                buttons_up=not conflict,other=other,stuck=done[i],missing=int(flags["omitted"].sum()),
                attempts=int(flags["proposed"].sum()),levels=int(raw_keys.sum()),delivered=delivered,
                lifts=lifted,ticks=int(flags["active"].sum()),strokes=marks,last_mark=end,first_key=first,
                reported=int(flags["reported"].sum()),receipt=int(flags["receipt"].sum()),keys=taps))
    return result
