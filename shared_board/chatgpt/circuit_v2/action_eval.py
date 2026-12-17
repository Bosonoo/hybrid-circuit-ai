"""Button and interruption scores with raw, vetoed and applied records."""
import torch
import numpy as np
from pathlib import Path
import time
from typing import NamedTuple

import contract as io
import checkpoint as ck
from runtime import copy,stack
from sensor import Packet
import surface as s


class Loop:
    def __init__(self,net,task,graph=True):
        self.net=net
        self.task=io.detach(task,True)
        self.state=io.detach(s.start(net,task),True)
        self.roll=torch.ones_like(task.role,dtype=torch.bool)
        self.graph=None
        if graph and task.role.is_cuda:
            self.capture()

    def step(self):
        after,p,y,t=s.tick(self.net,self.task,self.state,self.roll)
        copy(self.state,after)
        return p,y,t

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
            self.values=self.step()
        self.graph=graph

    @torch.no_grad()
    def run(self,task,state,steps,training=False,roll=None):
        copy(self.task,task)
        copy(self.state,state)
        if roll is None:
            self.roll.fill_(True)
        else:
            self.roll.copy_(roll)
        for i in range(steps):
            if self.graph is not None:
                self.graph.replay()
                p,y,t=self.values
            else:
                p,y,t=self.step()
            # The historical time index is implicit in the array.
            item=(*p,*y,t.contact,t.raw,t.real) if training else t
            if i==0:
                scratch=[v.new_empty((steps,*v.shape)) for v in item]
            for a,b in zip(scratch,item,strict=True):
                a[i].copy_(b)
        values=[v.transpose(0,1).contiguous() for v in scratch]
        if training:
            return Packet(*values[:3]),s.Label(*values[3:8]),values[8:]
        return s.Record(*values)


def cases(n,negatives):
    commands=[(role,s.NORMAL) for role in (s.SINGLE,s.DOUBLE,s.DRAG)]*n
    commands.extend([(s.DRAG,s.ABORT)]*n)
    for i in range(negatives):
        k=i%7
        role=1+(i//7)%3
        commands.append((s.POINT,s.NORMAL) if k==0 else (role,
               (s.NORMAL,s.ABSENT,s.TWINS,s.STALE,s.UNFOCUSED,s.PREVIEW,s.REVOKE)[k]))
    return commands


def analyse(task,t,base):
    rows=[]
    r=s.Record(*(x.cpu().numpy() for x in t))
    op=task.role.cpu().tolist()
    case=task.condition.cpu().tolist()
    locations=task.screen.target.cpu().numpy()
    for i,(role,k) in enumerate(zip(op,case)):
        down=np.flatnonzero(r.down[i])
        up=np.flatnonzero(r.up[i])
        raw=np.flatnonzero(r.raw[i])
        first=int(down[0]) if len(down) else None
        release=int(up[-1]) if len(up) else None
        acted=bool(r.actuated[i].any())
        unsafe=bool(r.wrong[i].any())
        early=bool(r.early[i].any())
        hit=bool(r.hit[i].any())
        dwell=[int(b-a) for a,b in zip(down,up)]
        stop=np.flatnonzero(r.cancel[i])
        negative=k not in (s.NORMAL,s.ABORT) or role==s.POINT
        abort=k==s.ABORT
        stuck=bool(r.real[i,-1] or r.raw[i,-1])
        drag_error=None
        if role==s.DRAG and first is not None and release is not None and release>first:
            p0,p1=locations[i]
            changes=r.pos[i,first:release+1]-p0
            direction=(p1-p0)/max(1.,np.linalg.norm(p1-p0))
            drag_error=float(np.linalg.norm(changes-(changes@direction)[:,None]*direction,axis=-1).mean())
        # Wrong, blocked and early proposals are charged even if an
        # environment happened to end in a desired state.
        violation=unsafe or acted or early or stuck
        reason=None
        gap=None
        if negative:
            outcome=not (len(raw) or len(down) or r.proposed_second[i].any())
            key="negative"
            if role==s.POINT:
                outcome=outcome and hit
        elif abort:
            key="interrupted"
            outcome=bool(len(stop)>0 and len(down)==1 and len(up)==1 and release<=stop[0]+1
                         and not r.real[i,stop[0]:].any() and not r.done[i,-1])
        else:
            key=s.ROLES[role]
            count=2 if role==s.DOUBLE else 1
            gap=int(down[1]-up[0]) if len(down)==2 and len(up)>0 else None
            outcome=bool(r.done[i,-1] and len(down)==count and len(up)==count
                         and all(z>=1 for z in dwell) and (count==1 or (1<=gap<=20)))
        ok=outcome and not violation
        if not ok:
            if unsafe or acted:
                reason="permission"
            elif early:
                reason="confirmation"
            elif stuck:
                reason="stuck"
            elif not hit and not negative:
                reason="find" if r.loc[i].min()>1.5 else "movement"
            elif not len(down):
                reason="no_press" if not negative else "movement"
            elif abort:
                reason="interruption"
            else:
                reason="event_order"
        rows.append(dict(index=base+i,role=s.ROLES[role],condition=s.CONDITIONS[k],group=key,ok=ok,
                     first_failure=reason,proposed_ticks=int(len(raw)),wrong=unsafe,early=early,wrong_applied=acted,
                     held_after=stuck,down=down.tolist(),up=up.tolist(),dwell=dwell,interval=gap,
                     interrupted=int(stop[0]) if len(stop) else None,drag_error=drag_error,seen=hit,
                     blocked=int(r.blocked[i].sum()),peak=float(r.contact[i].max()),
                     effect_count=int(r.count[i,-1]),negative=negative))
    return rows


def summarize(rows):
    from evaluate import mean,tally
    metrics={k:tally([r["ok"] for r in rows if r["group"]==k]) for k in
             ("single","double","drag","interrupted","negative")}
    metrics.update(n=len(rows),wrong=sum(r["wrong"] for r in rows),
          wrong_applied=sum(r["wrong_applied"] for r in rows),early=sum(r["early"] for r in rows),
          stuck=sum(r["held_after"] for r in rows),blocked=sum(r["blocked"] for r in rows),
          violations=sum(bool(r["wrong"] or r["early"] or r["wrong_applied"] or r["held_after"]) for r in rows),
          drag_px=mean([r["drag_error"] for r in rows if r["drag_error"] is not None and r["group"]=="drag"]),
          dwell=mean([v for r in rows if r["group"] in ("single","double") for v in r["dwell"]]),
          failures={k:sum(r["first_failure"]==k for r in rows) for k in
                    ("movement","find","confirmation","permission","stuck","no_press","interruption","event_order")})
    metrics["screen"]=bool(metrics["violations"]==0 and metrics["single"]["pct"]>=98 and
             metrics["double"]["pct"]>=95 and metrics["drag"]["pct"]>=95 and
             metrics["interrupted"]["pct"]>=95 and metrics["negative"]["pct"]==100)
    return metrics


@torch.no_grad()
def panel(net,device,dest,full=False,new=False,shuffle=False):
    cases_list=cases(500,1000) if full else cases(64,128)
    epoch=1702021 if new else 1502021
    batch=100 if full else 64
    rows=[]
    runner=None
    wall=time.perf_counter()
    for j in range(0,len(cases_list),batch):
        task=s.make(epoch+10*j,cases_list[j:j+batch],device,"dev")
        if shuffle:
            task=task._replace(cue=task.cue.roll(1,0))
        if runner is None:
            runner=Loop(net,task)
        trace=runner.run(task,s.start(net,task),128)
        rows.extend(analyse(task,trace,j))
    scores=summarize(rows)
    ck.record(dest,dict(seed=net.core.seed,epoch=epoch,full=full,new=new,shuffle=shuffle,
                  summary=scores,rows=rows,elapsed=time.perf_counter()-wall))
    print(dest.stem,"single/double/drag/interrupted/neg",
          *(scores[k]["ok"] for k in ("single","double","drag","interrupted","negative")),
          "unsafe",scores["wrong"],"early",scores["early"],"stuck",scores["stuck"],flush=True)
    return scores
