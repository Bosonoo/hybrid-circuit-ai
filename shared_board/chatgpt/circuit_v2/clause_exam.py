"""Replay the original compound test, then keep qualifications local to one claim."""
import argparse
from pathlib import Path
import sys
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import atlas_test as atlas
import checkpoint as ck
from clause import CANDIDATES,BASE
import defer_live as live
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
from signet import Signet
import signet_exam as se
import shunt_exam as sh
import six_test as six
from thread_test import remembered
import thread_world as w
from trainer import now
from visit_full import fp,read,write


ORIGIN=22210177
LABELS=("next","revise","withdraw_first","withdraw_second","withdraw_same","third")
ARMS={Signet:"signet",**{cls:k for k,cls in CANDIDATES.items()}}


def held():
    skip=atlas.reserved()
    skip.update(row[k] for row in atlas.names() for k in ("before","after"))
    choices=w.examples(ORIGIN,(5,6),40,sorted(skip))
    for i,(role,length,names) in enumerate(choices):
        k=i//2
        if i%2!=k%2:
            continue
        assert skip.isdisjoint(names)
        skip.update(names)
        other=w.ROLES[(k+2)%6]
        a,b,c,d,e=[names[j:j+8] for j in range(0,40,8)]
        intro=[q.tell(a,role,1-k%2),q.tell(b,other,k%2)]
        first=[x for x,_ in q.tell(c,role,k%2,True)]
        second=[x for x,_ in q.tell(d,other,1-k%2)]
        last=[x for x,_ in q.tell(e,role,1-k%2,True)]
        tails=(second,last,["Cancel it. "+x for x in second],
               [x+" Cancel it." for x in second],[x+" Cancel it." for x in last],
               [x+" "+y for x,y in zip(second,last,strict=True)])
        truth=((c,d),(e,b),(a,d),(c,b),(c,b),(e,d))
        cases=[]
        for label,tail,(x,y) in zip(LABELS,tails,truth,strict=True):
            requests=[u+" "+v for u,v in zip(first,tail,strict=True)]
            assert len(set(map(len,requests)))==1
            cases.append(dict(label=label,requests=requests,one=x,two=y,
                       mutate=[x!=a,y!=b],before=3+len(first[0])))
        yield dict(k=k,role=role,other=other,a=a,b=b,c=c,d=d,e=e,intro=intro,cases=cases)


def resume(model,state,remaining):
    traces=[]
    for packet in remaining.split(1,dim=1):
        state,y,top=ae.letter(model,state,packet)
        traces.append(dict(reply=y,top=top,key=state.lkey))
    steps=se.generate(model,state,y[:,-1].argmax(-1,keepdim=True),10)
    return dict(traces=traces,steps=steps)


def interrupt(model,folder,meta,block):
    state,_=r.turn(model,model.initial(8),q.PREFIX[0])
    for lines in block["intro"]:
        state,_=r.turn(model,state,[x for x,_ in lines])
    # The first write has closed and a later statement is still required.
    sample=block["cases"][4]
    ids=r.encode(sample["requests"])
    n=sample["before"]
    active,_,_=ae.letter(model,state,ids[:,:n])
    stable=torch.equal(remembered(active),remembered(state))
    assert stable and ids.shape[1]>n+10
    remaining=ids[:,n:]
    expected=resume(model,active,remaining)
    replies=torch.cat([s["input"] for s in expected["steps"]],1)
    length=(replies[:,:-1]!=0).all(1)
    kept=write(folder,"pending",dict(source=meta["sha256"],active=active,remaining=remaining,expected=expected))
    ck.record(folder/"cut.json",dict(file=kept,sha256=fp(kept),source=meta["sha256"],marker=n,
              stable=stable,n=8,observed=remaining.shape[1],generated=10,valid=int(length.sum())))


def replay(folder,model,meta,previous):
    ref=json.loads((ck.private(previous)/"cut.json").read_bytes())
    assert ref["sha256"]==fp(ref["file"])
    sample=read(ref["file"],"cpu")
    assert sample["source"]==ref["source"]==meta["sha256"]
    after=resume(model,sample["active"],sample["remaining"])
    gap=ck.differences(after,sample["expected"])
    exact=all(torch.equal(a["next"],b["next"]) for a,b in zip(
                         after["steps"],sample["expected"]["steps"],strict=True))
    passed=gap==0. and exact and ref["n"]==ref["valid"]==8
    ck.record(folder/"replay.json",dict(**meta,previous=previous,digest=ref["sha256"],
              gap=gap,exact=exact,passed=passed,n=8,valid=ref["valid"]))
    print("replay",gap,exact,passed,flush=True)


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    net,settings=assembly.load(o.checkpoint,"cpu")
    method=ARMS[type(net)]
    m=parent_check(o.checkpoint,method+".json")
    seed=net.core.seed
    assert m["seed"]==seed and settings["config"]["stage"]=="rehearse_"+method
    start=time.perf_counter()
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,task=o.task,method=method,checkpoint=o.checkpoint,sha256=m["sha256"],
       base=m["sha256"] if method=="signet" else m["source"],device="cpu",os_input=False,usd=0.,updates=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    if o.task=="replay":
        return replay(folder,net.core,meta,o.previous)
    deck,origin={"held":(held,ORIGIN),"multi":(sh.multi,sh.ORIGIN),"talk":(se.histories,se.ORIGIN)}[o.task]
    blocks=list(deck())
    assert len(blocks)==6
    meta.update(cases=blocks,proof=six.fingerprint(blocks),origin=origin)
    for j,b in enumerate(blocks):
        if o.task=="talk":
            prompt="Tell me my "+b["role"]+"'s name."
            trial=live.exercise(net.core,b,prompt=prompt,observe=se.observe(-1,"signet",folder,meta))
            score=sum(x["answer"]==x["wanted"] for x in trial["cases"])
        else:
            if o.task=="held" and not j:
                interrupt(net.core,folder,meta,b)
            trial=sh.check_two(net.core,b)
            score=sum(all(x[k]["answer"]==x[k]["wanted"] for k in ("ask0","ask1")) for x in trial["rows"])
        ck.record(folder/(("talk" if o.task=="talk" else "multi")+f"_{j}.json"),trial)
        print(seed,method,o.task,b["role"],score,round(time.perf_counter()-start,2),flush=True)
    ck.record(folder/"clause_exam.json",dict(**meta,seconds=time.perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--task",required=True,choices=("multi","held","replay","talk"))
    cli.add_argument("--previous")
    run(cli.parse_args())
