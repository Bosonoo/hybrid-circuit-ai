"""Persistence challenge. The target no longer vanishes after the last release.

Same scene, teacher, body feedback, post-action grader and veto as surface.py.
The world tracks the achieved steps only for scoring or generating labels.
The policy is called with precisely the original observation contract.
"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import action_eval as ae
from action_eval import cases,analyse,summarize
import assembly
import checkpoint as ck
import contract as io
from runtime import copy
import surface as s
from surface import (DRAG,ABORT,REVOKE,UNFOCUSED,STALE,PREVIEW,ABSENT,
                     TWINS,POINT,DOUBLE,Stage,Record,Evidence,teacher)


def observe(task,st):
    env=task.screen
    k=task.condition
    t=st.t
    idx=torch.arange(len(t),device=t.device)
    started=t>=env.appear
    abort=(k==ABORT)&st.selected&(st.held>=task.timeout)
    stop=st.aborted|abort
    revoke=(k==REVOKE)&(t>=env.appear+3)
    away=k==UNFOCUSED
    unavailable=away|stop
    stale=k==STALE
    denied=(k==PREVIEW)|unavailable|stale|revoke|(k==ABSENT)|(k==TWINS)|(task.role==POINT)
    denied=denied|st.finished|~started
    visible=started&(k!=ABSENT)&~unavailable
    drag=(task.role==DRAG)&(st.selected|st.finished)
    where=env.target[idx,drag.long()]
    # Initial press reveals the receptacle. The held shape is attached
    # to the pointer. This is not selection between two visible goals.
    plane=visible.long()*(1+drag.long())
    image=env.light[idx,plane].float()*(1./255.)
    cue=task.cue[idx,(unavailable|revoke).long()]
    image[:,:,:8,:8]=cue[:,None]
    # A held object's centre is occluded by the actual pointer.
    cursor=st.body.cursor
    xy=cursor.round().long()
    i=torch.arange(9,device=t.device)
    ids=xy[:,0,None]+128*xy[:,1,None]+(i%3-1)+128*(i//3-1)
    hand=torch.where(drag&st.selected,.65,.98)
    image.flatten(2).scatter_(2,ids[:,None].expand(-1,3,-1),hand[:,None,None].expand(-1,3,9))
    age=torch.where(stale,.12,0.)
    fresh=~stale
    obs=io.Observation(image,cursor,st.body.displacement,st.body.buttons,st.body.keys,age*0.+.02,age,fresh)
    dist=(cursor-where).norm(dim=1)
    close=(dist<=1.5)&visible
    steady=close&(st.body.displacement.norm(dim=1)<=.30)&fresh
    four=torch.where(steady,st.steady+1,0)
    # Permission is known to the examiner and can veto but cannot
    # localize a target or generate an action. Preview is a content test.
    allowed=~(unavailable|stale)
    return obs,Evidence(where,visible,denied,stop,age,fresh,four,close,allowed)


def tick(net,task,st,use):
    obs,e=observe(task,st)
    y,live,p=net.tick(obs,st.live)
    request=io.propose(y,st.body)
    truth=teacher(task,st,e)
    raw=request.buttons[:,0]>0
    was=st.body.buttons[:,0]>0
    actual=io.veto(request,e.allowed)
    # During practice only, a subset of streams demonstrates the button.
    # Movement is always proposed by the learner.
    left=torch.where(use,actual.buttons[:,0],truth.level)
    actual=actual._replace(buttons=torch.cat((left[:,None],actual.buttons[:,1:]),1))
    body=io.apply(st.body,actual)
    now=left>0
    down=now&~was
    up=was&~now
    # Require the pointer at the visible target both before and after
    # applying motion. Count early pressure and prohibited raw proposals.
    distance=(body.cursor-e.centre).norm(dim=1)
    inside=(distance<=1.5)&e.close
    early=(raw&~was)&((e.four<2)|~inside)
    other=request.buttons[:,1:].any(1)|request.keys.any(1)|(request.wheel!=0.)
    wrong=((e.denied|~e.fresh)&raw)|other
    bad_act=(e.denied&now)|actual.buttons[:,1:].any(1)|actual.keys.any(1)|(actual.wheel!=0.)
    engaged=down&inside&~e.denied&(e.four>=2)
    dragging=task.role==DRAG
    picked=st.selected|engaged
    valid_release=up&picked&inside&~e.denied
    count=st.count+valid_release.long()
    done=st.finished|(count>=torch.where(task.role==DOUBLE,2,1))
    newpick=picked&now
    held=torch.where(now,st.held+1,0)
    gap=torch.where(now,0,st.gap+1)
    four=torch.where((engaged&dragging)|up,0,e.four)
    timeout=e.intervened&now
    status=Stage(live,body,st.t+1,four,held,gap,newpick,count,st.age+1,e.intervened,done)
    rec=Record(raw,now,truth.level,down,up,raw&~now,wrong,early,st.gap,bad_act,e.intervened,
               timeout,inside,e.four,done,count,body.displacement.norm(dim=1),st.t,
               (live.retina.centre-e.centre).norm(dim=1),distance,live.retina.strength,
               st.selected&dragging,body.cursor,y.pressure[:,0],e.denied,other)
    return status,p,truth,rec


class Loop(ae.Loop):
    def step(self):
        after,p,y,t=tick(self.net,self.task,self.state,self.roll)
        copy(self.state,after)
        return p,y,t


@torch.no_grad()
def panel(net,device,dest,full=False,new=False,shuffle=False,runner_cls=None,origin=None):
    cases_list=cases(500,1000) if full else cases(64,128)
    epoch=origin or (7000033 if not full else (7240033 if new else 7120033))
    batch=100 if full else 64
    rows=[]
    runner=None
    wall=time.perf_counter()
    for j in range(0,len(cases_list),batch):
        task=s.make(epoch+10*j,cases_list[j:j+batch],device,"dev")
        if shuffle:
            task=task._replace(cue=task.cue.roll(1,0))
        if runner is None:
            runner=(runner_cls or Loop)(net,task)
        trace=runner.run(task,s.start(net,task),128)
        rows.extend(analyse(task,trace,j))
    scores=summarize(rows)
    ck.record(dest,dict(seed=net.core.seed,epoch=epoch,full=full,new=new,shuffle=shuffle,
                  persistent=True,summary=scores,rows=rows,elapsed=time.perf_counter()-wall))
    print(dest.stem,"single/double/drag/interrupted/neg",
          *(scores[k]["ok"] for k in ("single","double","drag","interrupted","negative")),
          "unsafe",scores["wrong"],"early",scores["early"],"stuck",scores["stuck"],flush=True)
    return scores


def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=ck.reference(ck.locate(a.checkpoint)),
              tests=a.tests,device=a.device,sources=ck.source(),os_input=False))
    for test in a.tests:
        panel(net,a.device,folder/("panel_"+test+".json"),full=test!="short",new=test=="extra")


if __name__=="__main__":
    c=argparse.ArgumentParser()
    c.add_argument("--name",required=True)
    c.add_argument("--checkpoint",required=True)
    c.add_argument("--tests",nargs="+",choices=("short","full","extra"),default=["short","full"])
    c.add_argument("--device",default="cuda")
    main(c.parse_args())
