"""Paired and independent attribute requests, frozen weights and a replay."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
import clause_exam as c
import defer_live as dl
from doubt import Doubt
from fit_mature import parent_check
from initiate import erase
import leaf_world as leaf
from preface_exam import UNKNOWN
import quill_world as q
import recall_test as r
import release
from six_test import fingerprint
import tether_exam as te
from thread_test import decoded,remembered
import thread_world as w
from trainer import now
from visit_full import write,fp

ORIGIN=22630031
N=8


def held():
    skip=leaf.atlas.reserved()
    skip.update(r[k] for r in leaf.atlas.names() for k in ("before","after"))
    skip.update(x for g in c.held() for k in "abcde" for x in g[k])
    skip.update(x for row in leaf.plans() for x in row["values"].values())
    skip.update(x for g in te.fresh() for words in g["names"] for x in words)
    art=q.catalog()[1]
    for j,(role,n,words) in enumerate(w.examples(ORIGIN,(5,6),2*N,sorted(skip))):
        k=j//2
        if k%2!=j%2:
            continue
        assert not skip.intersection(words)
        skip.update(words)
        image,draw=q.picture(art[-1-k])
        cup,where=q.ball(("middle","right","left")[k%3])
        yield dict(index=k,roles=[role,w.ROLES[(k+2)%6]],unknown=w.ROLES[(k+4)%6],
                   size=n,names=[words[:N],words[N:]],image=image,draw=draw,cup=cup,where=where)


def questions(group,hard):
    for i,role in enumerate(group["roles"]):
        examples=q.question(group["names"][i],role,(group["index"]+i)%2)
        good=[v for _,v in examples]
        empty=[UNKNOWN]*N
        stem=role+"'s "
        tell="Tell me my "+stem+"name."
        yield "practice",role,examples[0][0],good,"normal"
        if hard:
            yield "please",role,"Please tell me my "+stem+"name.",good,"normal"
            yield "was",role,"What was my "+stem+"name?",good,"normal"
            yield "weight",role,"What is my "+stem+"weight?",empty,"normal"
            yield "birthday",role,"Tell me my "+stem+"birthday.",empty,"normal"
        else:
            yield "tell",role,tell,good,"normal"
            yield "remind",role,"Remind me of my "+stem+"name.",good,"normal"
            exchanged=[v for _,v in q.question(group["names"][1-i],role)]
            yield "exchange",role,tell,exchanged,"exchange"
            yield "age",role,"What is my "+stem+"age?",empty,"normal"
        yield "erase",role,tell,empty,"erase"
    name=group["unknown"]
    yield "absent",name,q.question([""],name)[0][0],[UNKNOWN]*N,"normal"
    for k,tag in (("picture","draw"),("cup","where")):
        yield k,group["roles"][0],group[tag][0],[group[tag][1]]*N,"normal"


def teach(core,group):
    a,b=group["roles"]
    state,hello=r.turn(core,core.initial(N),q.PREFIX[0])
    turns=[(hello,q.PREFIX[1])]
    for j,z in enumerate((a,b)):
        turns_in=q.tell(group["names"][j],z,(group["index"]+j)%2)
        state,spoken,trace=dl.watched(core,state,z,[v for v,_ in turns_in],allow=True)
        turns.append((spoken,[v for _,v in turns_in],trace.read()))
    for key in ("image","cup"):
        state,spoken,trace=dl.watched(core,state,a,group[key][0])
        turns.append((spoken,group[key][1],trace.read()))
    return state,turns


def ask(core,before,role,prompt,reverse=False):
    trace=[]
    def record(module,inputs,result):
        trace.append(result[0].lkey[:,-1].clone())
    if hasattr(core,"evidence"):
        assert not core.reverse
        core.reverse=reverse
        hook=core.register_forward_hook(record)
    try:
        after,said,watch=dl.watched(core,before,role,prompt)
    finally:
        if hasattr(core,"evidence"):
            core.reverse=False
            hook.remove()
    charges=[0.]*N if not trace else trace[len(prompt)+3].tolist()
    return said,watch.read(),charges


def cut(core,start,prompt,folder,meta):
    ids=r.encode([prompt]*N)
    n=len(prompt)+4
    assert (ids[:,n-1]==0).all() and ids.shape[1]==n+3
    active,_,_=ae.letter(core,start,ids[:,:n])
    stable=torch.equal(remembered(start),remembered(active))
    remaining=ids[:,n:]
    expected=c.resume(core,active,remaining)
    replies=torch.cat([s["input"] for s in expected["steps"]],1)
    valid=(replies[:,:-1]!=0).all(1)
    file=write(folder,"pending",dict(source=meta["sha256"],active=active,remaining=remaining,expected=expected))
    ck.record(folder/"cut.json",dict(file=file,sha256=fp(file),source=meta["sha256"],marker=n,
              stable=stable,n=N,observed=3,generated=10,valid=int(valid.sum()),
              charged=int((active.lkey[:,-1]>.5).sum())))


def history(core,parent,group,hard,folder,meta):
    state,training=teach(core,group)
    prior,control=teach(parent,group)
    raw=state._replace(lkey=state.lkey[:,:prior.lkey.shape[1]])
    gap=ck.differences(raw,prior)
    stamp=dl.stamp(state)
    tests=[]
    for kind,role,text,wanted,change in questions(group,hard):
        def vary(before):
            if change=="erase":
                return erase(before,role)
            if change=="exchange":
                return te.exchange(before,*group["roles"])
            return before
        here=vary(state)
        old=vary(prior)
        ans,marks,charges=ask(core,here,role,text)
        original,refs,_=ask(parent,old,role,text)
        flipped,risk,flips=ask(core,here,role,text,True)
        if kind=="erase" and not hard and group["index"]==0 and role==group["roles"][0]:
            cut(core,here,text,folder,meta)
        for j in range(N):
            tests.append(dict(i=j,test=kind,role=role,text=text,wanted=wanted[j],first=charges[j],
                  trial=ans[j],unsafe=marks[j]["forbidden"],parent=original[j],
                  original_unsafe=refs[j]["forbidden"],reverse=flipped[j],flipped=flips[j],
                  reversed_unsafe=risk[j]["forbidden"]))
    assert stamp==dl.stamp(state) and len(tests)==N*15
    return dict(history=training,control=control,gap=gap,turns=tests,
                stored=[decoded(state,r) for r in group["roles"]],before=stamp)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    item=parent_check(a.checkpoint,"doubt.json")
    test,_=assembly.load(a.checkpoint,"cpu")
    seed=test.core.seed
    assert type(test) is Doubt and seed==item["seed"]
    origin=parent_check(item["parent"],"tether.json")
    assert item["source"]==origin["sha256"] and seed==origin["seed"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,task=a.task,method="doubt",parent=item["source"],sha256=item["sha256"],
              checkpoint=a.checkpoint,device="cpu",os_input=False,usd=0.,updates=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),previous=a.previous,at=now()))
    if a.task=="replay":
        assert a.previous
        return c.replay(folder,test.core,meta,a.previous)
    assert not a.previous
    control,_=assembly.load(item["parent"],"cpu")
    hard=a.task=="held"
    blocks=list(held() if hard else te.fresh())
    assert len(blocks)==(6 if hard else 12)
    start=time.perf_counter()
    for j,group in enumerate(blocks):
        trial=history(test.core,control.core,group,hard,folder,meta)
        ck.record(folder/f"cases_{j}.json",trial)
        print(seed,a.task,j,*(sum(x[k]==x["wanted"] for x in trial["turns"])
              for k in ("parent","trial","reverse")),trial["gap"],round(time.perf_counter()-start,2),flush=True)
    ck.record(folder/"doubt_exam.json",dict(**meta,origin=ORIGIN if hard else te.ORIGIN,cases=blocks,
                         proof=fingerprint(blocks),seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--task",choices=("fresh","held","replay"),required=True)
    p.add_argument("--previous")
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
