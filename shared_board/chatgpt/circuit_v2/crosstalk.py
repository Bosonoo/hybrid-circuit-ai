"""Ablate only the winning read on a copy of the electrical state.

All hooks, context inspection and dialogue comparison belong to the examiner.
The tested circuit never sees a task flag, a desired answer or an old transcript.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import checks
import defer_after as da
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
from six_test import fingerprint
from thread_test import decoded
import thread_world as w
import trail_memory as z
from trainer import now


SEED=21131087
LENGTH=(3,4,6,7)
N=4


def deck():
    banned=[a for _,_,names in w.practice()+w.held() for a in names]
    held=q.catalog()[1]
    assert not set(held)&set(release.legacy().dw.PRACTISED)
    chosen=list(w.examples(SEED,LENGTH,N,banned))
    for i,(role,size,values) in enumerate(chosen):
        picture,draw=q.picture(held[i%len(held)])
        yield dict(role=role,size=size,values=values,form=i%2,picture=picture[0],
                   draw=draw[0],wanted=draw[1])


class Contact:
    def __init__(self,core,block):
        self.enabled=block
        self.observations=[]
        self.handle=core.onset.register_forward_hook(self.record)

    def record(self,layer,args,voltages):
        value,selected=voltages.max(1)
        self.observations.append(torch.stack((value,selected),1))
        if self.enabled:
            # An already losing write must never be promoted by the ablation.
            return torch.where((selected>=6)[:,None],0.,voltages)
        return None

    def close(self):
        self.handle.remove()

    def convert(self,questions,replies):
        # The examiner ignores artificial batch padding after a terminal.
        table=torch.stack(self.observations,1)
        contacts=[]
        for i,(question,reply) in enumerate(zip(questions,replies,strict=True)):
            raw="Q: "+question+"\nA: "
            full=raw+reply+"\n"
            assert len(full)<=table.size(1)
            portion=table[i,:len(full)]
            logs=[]
            for j in (portion[:,0]>.45).nonzero().flatten().tolist():
                a,k=portion[j].tolist()
                logs.append(dict(step=j,peak=a,read=k>=6,role=w.ROLES[int(k)%6],
                           prompt=j<len(raw),context=full[max(0,j-29):j+1],next=full[j+1:j+2]))
            contacts.append(logs)
        return contacts


def trial(net,state,questions,blocked):
    n=len(state.links)
    lines=questions if not isinstance(questions,str) else [questions]*n
    monitor=Contact(net.core,blocked)
    try:
        after,answers=r.turn(net.core,state,lines)
    finally:
        monitor.close()
    return after,answers,monitor.convert(lines,answers)


def copies(net,before,prompt,truth,base):
    after,answer,events=trial(net,before,prompt,False)
    again,repeat,logs=trial(net,before,prompt,False)
    assert answer==repeat and logs==events and ck.differences(after,again)==0.
    _,quiet,muted=trial(net,before,prompt,True)
    assert len(answer)==len(truth)==len(base)
    return after,[dict(wanted=v,normal=normal,muted=zero,parent=parent,events=x,blocked_events=y)
               for v,normal,zero,parent,x,y in zip(truth,answer,quiet,base,events,muted,strict=True)]


def fixtures(net,parent,seed):
    cases=json.loads((release.HOME/"release.json").read_bytes())["fixtures"][seed-1]
    supplied=checks.retention(net,seed)
    baseline=checks.retention(parent,seed)
    previous=net.initial(1).charges
    rows=[]
    for i,(prompt,wanted,base) in enumerate(zip(cases["questions"],cases["wanted"],baseline["answers"],strict=True)):
        names={role:decoded(previous,role)[0] for role in w.ROLES}
        previous,record=copies(net,previous,prompt,[wanted],[base])
        assert record[0]["normal"]==supplied["answers"][i]
        rows.append(dict(i=i,prompt=prompt,names=names,**record[0]))
    return rows


def matched(net,parent,group):
    role=group["role"]
    lesson=q.tell(group["values"],role,group["form"])
    ask=q.question(group["values"],role,1-group["form"])
    prompts=[p for p,_ in ask]
    reply=[v for _,v in ask]
    def prepare(net):
        state,_=r.turn(net.core,net.initial(N).charges,q.PREFIX[0])
        state,_=r.turn(net.core,state,[p for p,_ in lesson])
        state,_=r.turn(net.core,state,group["picture"])
        return state
    current=prepare(net)
    base=prepare(parent)
    _,art=r.turn(parent.core,base,group["draw"])
    _,name=r.turn(parent.core,base,prompts)
    _,drawing=copies(net,current,group["draw"],[group["wanted"]]*N,art)
    _,spoken=copies(net,current,prompts,reply,name)
    return dict(picture=drawing,words=spoken,names=decoded(current,role))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    start=time.perf_counter()
    net,d=assembly.load(a.checkpoint,"cpu")
    stage=d["config"]["stage"].removeprefix("rehearse_")
    source=parent_check(a.checkpoint,stage+".json")
    roots={"trailline":z.LineTrail,"deferafter_late":da.After}
    assert type(net) is roots[stage]
    parentline=source
    if stage!="trailline":
        parentline=parent_check(source["parent"],"trailline.json")
        assert parentline["sha256"]==source["source"]
    prior=parent_check(parentline["checkpoint_parent"],"dock.json")
    assert prior["sha256"]==parentline["source"] and prior["seed"]==net.core.seed==source["seed"]
    parent,_=assembly.load(prior["checkpoint"],"cpu")
    seed=net.core.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    packets=list(deck())
    meta=dict(seed=seed,checkpoint=a.checkpoint,stage=stage,sha256=source["sha256"],dock=prior["sha256"],
             trials=len(packets)*N,proof=fingerprint(packets),origin=SEED,os_input=False,usd=0,updates=0,
             device="cpu",repeat=0.,teacher="text only")
    ck.record(folder/"settings.json",dict(**meta,groups=packets,sources=ck.source(),at=now()))
    legacy=fixtures(net,parent,seed)
    ck.record(folder/"fixture.json",legacy)
    print("fixture",[(x["i"],x["muted"]==x["wanted"]) for x in legacy
                      if x["normal"]!=x["wanted"] and x["parent"]==x["wanted"]],flush=True)
    for i,group in enumerate(packets):
        logs=matched(net,parent,group)
        ck.record(folder/f"match_{i:02d}.json",logs)
        if i%4==3:
            print(i+1,round(time.perf_counter()-start,2),flush=True)
    ck.record(folder/"crosstalk.json",dict(**meta,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
