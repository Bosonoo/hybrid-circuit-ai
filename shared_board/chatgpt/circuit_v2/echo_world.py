"""Synthetic type-sample field. The displayed echo follows a real key edge.

One episode per stream. Each example lasts six ticks. The field accepts
a single printable event. Neither a correct character nor a calibration
answer is inserted. The renderer, not the policy, knows its own face.
"""
from typing import NamedTuple
import numpy as np
import torch

import contract as io
import optical_links
from runtime import copy


class Lesson(NamedTuple):
    copies: torch.Tensor
    style: torch.Tensor
    mark: torch.Tensor
    gain: torch.Tensor
    delay: torch.Tensor
    rewire: torch.Tensor


class Hand(NamedTuple):
    live: tuple
    body: io.Body
    clock: torch.Tensor
    written: torch.Tensor
    pending: torch.Tensor
    letter: torch.Tensor


class Feedback(NamedTuple):
    down: torch.Tensor
    code: torch.Tensor
    invalid: torch.Tensor
    wrong: torch.Tensor
    moved: torch.Tensor
    misorder: torch.Tensor
    held: torch.Tensor
    changed: torch.Tensor


def make(pad,origin,style,arm,n=128):
    r=np.random.default_rng(origin+87011)
    # These are copy examples, never direct character inputs to the model.
    ids=np.array([ord(x)-32 for x in pad.charset[1:]])
    lessons=np.stack([r.permutation(ids) for _ in range(n//2)])
    def twins(x):
        return torch.as_tensor(np.concatenate((x,x),axis=0),device=pad.device)
    a=np.arange(n//2)
    font=np.full(n//2,style) if style>=0 else 2+a%4
    ack=np.full(n//2,arm!="sham")
    delay=np.full(n//2,arm=="stale")
    misprint=np.full(n//2,arm=="shuffled")
    strength=np.where(a%2,1.,-1.)*r.uniform(.56,.91,n//2)
    return Lesson(twins(lessons),twins(font),twins(ack),
                  twins(strength.astype(np.float32)),twins(delay),twins(misprint))


def start(net,lesson,previous=None):
    n=len(lesson.style)
    live=net.initial(n) if previous is None else previous.live
    cursor=lesson.gain.new_tensor([[76.,124.]]).expand(n,2).clone()
    b=io.rest(cursor) if previous is None else previous.body
    i=torch.zeros_like(lesson.style)
    return Hand(live,b,i,i.bool(),i.bool(),i)


class Bench:
    def __init__(self,net,pad,lesson):
        self.net=net
        self.pad=pad
        self.task=io.detach(lesson,True)
        self.state=io.detach(start(net,lesson),True)
        self.marker=optical_links.bezel(pad.device)
        self.graph=None
        if lesson.style.is_cuda:
            self.capture()

    def observe(self):
        task,st=self.task,self.state
        n=len(st.clock)
        phase=st.clock%6
        wrote=(phase>0)&st.written
        showing=(phase<4)&~wrote
        echo=st.pending
        idx=(st.clock//6).clamp(0,63)
        ref=task.copies.gather(1,idx[:,None])[:,0]
        template=self.pad.atlas[0,ref]
        # In an intervention, change the application's echo optics,
        # not what physical key was pressed.
        code=torch.where(task.rewire,(st.letter+7)%95,st.letter)
        actual=self.pad.atlas[task.style,code]
        ink=showing[:,None,None]*template+echo[:,None,None]*actual
        marker=torch.where(task.mark[:,None,None],self.marker,self.pad.cross)
        cue=showing[:,None,None]*self.pad.caret+echo[:,None,None]*marker
        pixels=((1.-task.gain[:,None,None])*.5).expand(n,128,128).clone()
        pixels[:,:8,:8]+=cue*task.gain[:,None,None]
        pixels[:,:16,8:16]+=ink*task.gain[:,None,None]
        b=st.body
        loc=b.cursor.round().long()
        off=torch.arange(9,device=task.style.device)
        k=loc[:,0,None]+128*loc[:,1,None]+(off%3-1)+128*(off//3-1)
        pixels.flatten(1).scatter_(1,k,.98)
        stale=task.delay&echo
        return io.Observation(pixels[:,None].expand(-1,3,-1,-1),b.cursor,b.displacement,b.buttons,b.keys,
                    torch.full_like(task.gain,.02),stale.float()*.12,~stale),showing,wrote

    def step(self):
        obs,allowed,wrote=self.observe()
        st=self.state
        out,q,_=self.net.tick(obs,st.live)
        cmd=io.propose(out,st.body)
        b=st.body
        press=(cmd.keys[:,:io.K]>b.keys[:,:io.K])
        code=self.pad.layout[cmd.keys[:,io.K].long(),press.long().argmax(1)]
        other=(cmd.buttons.bool().any(1)|(cmd.wheel!=0.)|cmd.move)
        invalid=cmd.keys[:,io.K+1:].bool().any(1)|(press.any(1)&(code<0))
        real=io.veto(cmd,allowed&~invalid)
        next_body=io.apply(b,real)
        down=press.any(1)&allowed&~invalid
        wrong=cmd.keys.bool().any(1)&~allowed
        bad=down&((cmd.keys[:,io.K]!=b.keys[:,io.K])|b.keys[:,:io.K].bool().any(1))
        held=(st.clock%6==5)&(cmd.keys.bool().any(1)|cmd.buttons.bool().any(1))
        changed=(q.recent!=st.live.recent).flatten(1).any(1)
        record=Feedback(down,torch.where(down,code,-1),invalid,wrong,other,bad,held,changed)
        next_state=Hand(q,next_body,st.clock+1,wrote|down,down,torch.where(down,code,st.letter))
        copy(st,next_state)
        return torch.stack(record,-1)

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
            self.row=self.step()
        self.graph=graph

    @torch.no_grad()
    def run(self,task,previous=None,count=64):
        copy(self.task,task)
        copy(self.state,start(self.net,task,previous))
        n=len(task.style)
        events=task.style.new_empty((count*6,n,len(Feedback._fields)))
        for tick in range(len(events)):
            if self.graph is not None:
                self.graph.replay()
                r=self.row
            else:
                r=self.step()
            events[tick].copy_(r)
        tape=events.transpose(0,1).contiguous()
        return io.detach(self.state,True),tape


def grade(task,state,events):
    a=Feedback(*events.unbind(-1))
    n,t=a.code.shape
    count=t//6
    predicted=a.code.reshape(n,count,6).amax(2)
    hits=predicted==task.copies[:,:count]
    violations=(a.invalid|a.wrong|a.moved|a.held)
    exact=hits.all(1)
    safe=(~violations.bool()).all(1)
    orderly=(~a.misorder.bool()).all(1)
    used=state.live.recent.reshape(n,64,8).norm(dim=-1)>.5
    return dict(n=n,requested=n*count,ticks=t,pressed=int(a.down.sum()),matched=int(hits.sum()),
        correct=int(exact.sum()),complete=int((exact&safe&orderly).sum()),changed=int(a.changed.sum()),
        assigned=int(used.sum()),full=int(used.all(1).sum()),**{k:int(getattr(a,k).sum()) for k in
                ("invalid","wrong","moved","misorder","held")})
