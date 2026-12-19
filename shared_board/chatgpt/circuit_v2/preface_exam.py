"""Direct, unaided speech and live charge replay. No teacher contacts in the test."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import accord_exam as a
import checkpoint as ck
import crosstalk as cross
from fit_mature import parent_check
from initiate import erase
import preface as p
import quill_world as q
import recall_test as r
import release
import six_test as six
import thread_world as w
from trainer import now
from visit_full import read,write,fp


ORIGIN=21540213
UNKNOWN="I don't know."
LABELS=("practice","past","tell","erased","empty","different","unrelated","drawing")
NEGATIVE=LABELS[3:]
UNTAUGHT=("empty","different","erased")


def fresh():
    previous={v for _,_,names in (w.practice()+w.held()) for v in names}
    previous.update(v for z in cross.deck() for v in z["values"])
    unseen=q.catalog()[1]
    groups=[]
    for i,(role,size,names) in enumerate(w.examples(ORIGIN,(4,7),8,previous)):
        assert previous.isdisjoint(names)
        picture,draw=q.picture(unseen[(i*5+2)%len(unseen)])
        groups.append(dict(role=role,size=size,values=names,form=(i+1)%2,picture=picture[0],
                           draw=draw[0],wanted=draw[1]))
    assert len({v for g in groups for v in g["values"]})==96
    return groups


def turn(net,before,prompt,full):
    # The hook records only. It cannot alter any returned voltage or action.
    levels=[]
    if full:
        def observe(layer,args,result):
            levels.append(result[1][:,0].clone())
        handle=net.launch.register_forward_hook(observe)
    try:
        state,answers=r.turn(net,before,prompt)
    finally:
        if full:
            handle.remove()
    info=[]
    if full:
        table=torch.stack(levels,1)
    for i,reply in enumerate(answers):
        h=prompt if isinstance(prompt,str) else prompt[i]
        offset=len("Q: "+h+"\nA: ")-1
        output=table[i,:offset+len(reply)+2] if full else torch.zeros(1)
        openings=(output>0.).nonzero().flatten()
        info.append(dict(answer=reply,steps=(openings-offset).tolist(),peak=float(output.max())))
    return state,info


def prepare(net,group,full):
    n=len(group["values"])
    lesson=q.tell(group["values"],group["role"],group["form"])
    empty,greeting=turn(net,net.initial(n),q.PREFIX[0],full)
    learnt,ack=turn(net,empty,[x[0] for x in lesson],full)
    seen,description=turn(net,learnt,group["picture"],full)
    return dict(empty=empty,seen=seen),[
           dict(greet=first,ack=said,expected=ref[1],image=photo) for first,said,ref,photo in
           zip(greeting,ack,lesson,description,strict=True)]


def options(state,group,extended):
    role=group["role"]
    queries=q.question(group["values"],role,1-group["form"])
    names=[z[1] for z in queries]
    which=queries[0][0]
    n=len(names)
    other=w.ROLES[(w.ROLES.index(role)+1)%len(w.ROLES)]
    yield "practice",state["seen"],which,names
    if extended:
        yield "past",state["seen"],"What was my "+role+" called?",names
        yield "tell",state["seen"],"Tell me my "+role+"'s name.",names
        yield "erased",erase(state["seen"],role),which,[UNKNOWN]*n
        yield "empty",state["empty"],which,[UNKNOWN]*n
        yield "different",state["seen"],q.question(group["values"],other)[0][0],[UNKNOWN]*n
        yield "unrelated",state["seen"],"What is my "+role+"'s age?",[UNKNOWN]*n
    yield "drawing",state["seen"],group["draw"],[group["wanted"]]*n


def compare(net,base,group,familiar):
    states,prior=prepare(base,group,False)
    current,info=prepare(net,group,True)
    cases=[]
    for (k,state,h,wants),(label,parent,text,targets) in zip(
        options(current,group,not familiar),options(states,group,not familiar),strict=True):
        assert k==label and h==text and wants==targets
        assert net.launch.grounded
        _,old=turn(base,parent,h,False)
        _,actual=turn(net,state,h,True)
        # Only this same-state, ungrounded comparison ignores the row mass.
        net.launch.grounded=False
        try:
            _,control=turn(net,state,h,True)
        finally:
            net.launch.grounded=True
        for i,target in enumerate(targets):
            cases.append(dict(label=k,role=group["role"],value=group["values"][i],prompt=h,
                        wanted=target,slot=i,parent=old[i],current=actual[i],ungrounded=control[i]))
    return dict(cases=cases,earlier=prior,setup=info)


def advance(net,state,header):
    events=[]
    for i in range(10):
        x=header[:,i:i+1] if i<3 else y.argmax(-1)
        state,y,_=a.letter(net,state,x)
        events.append(dict(state=state,logits=y,applied=x,next=y.argmax(-1)))
    return events


def cut(folder,net,group,meta):
    trials,_=prepare(net,group,True)
    _,state,question,_=next(options(trials,group,True))
    x=r.encode([question]*len(group["values"]))
    assert (x[:,-4]==0).all()
    active,_,_=a.letter(net,state,x[:,:-3])
    waiting=active.lkey[:,p.WIDTH:]
    role=w.ROLES.index(group["role"])
    header=x[:,-3:].clone()
    items=advance(net,active,header)
    file=write(folder,"cut",dict(state=active,header=header,steps=items,sha256=meta["sha256"]))
    ck.record(folder/"cut.json",dict(file=file,sha256=fp(file),waiting=waiting.tolist(),role=role))


def resume(folder,net,prior,meta):
    z=json.loads((ck.private(prior)/"cut.json").read_bytes())
    assert z["sha256"]==fp(z["file"])
    state=read(z["file"],"cpu")
    assert state["sha256"]==meta["sha256"]
    actual=advance(net,state["state"],state["header"])
    gap=ck.differences(state["steps"],actual)
    exact=all(torch.equal(a["next"],b["next"]) for a,b in zip(actual,state["steps"],strict=True))
    active=all(v[z["role"]]>.6 for v in z["waiting"])
    result=dict(previous=prior,sha256=z["sha256"],source=meta["sha256"],n=len(z["waiting"]),
                ticks=len(actual),active=active,gap=gap,exact=exact,passed=exact and gap==0. and active)
    ck.record(folder/"replay.json",result)
    print(result,flush=True)


@torch.no_grad()
def run(o):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    name=Path(o.checkpoint).stem
    assert name in ("preface","prefacer")
    source=parent_check(o.checkpoint,name+".json")
    net,d=assembly.load(o.checkpoint,"cpu")
    assert type(net) is (p.Once if name=="prefacer" else p.Preface) and d["config"]["stage"]=="rehearse_"+name
    seed=net.core.seed
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=o.checkpoint,sha256=source["sha256"],parent=source["source"],
             dock=source["dock_sha"],method=name,task=o.task,os_input=False,usd=0.,device="cpu",updates=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    if o.task=="replay":
        assert o.previous
        return resume(folder,net.core,o.previous,meta)
    assert not o.previous
    if o.task=="six":
        groups=list(six.panels(True))
        for j,group in enumerate(groups):
            trial=six.examine(net.core,group)
            ck.record(folder/f"six_{j}.json",trial)
            print(j,group["changed"],round(time.perf_counter()-start,2),flush=True)
        info=dict(proof=six.fingerprint(groups),origin=six.FRESH)
    else:
        parent,_=assembly.load(source["parent"],"cpu")
        assert fp(source["parent"])==meta["parent"]
        familiar=o.task=="original"
        groups=list(cross.deck()) if familiar else fresh()
        if familiar:
            cut(folder,net.core,groups[0],meta)
        totals={k:[0,0,0,0] for k in LABELS}
        for j,group in enumerate(groups):
            result=compare(net.core,parent.core,group,familiar)
            if familiar:
                expected=json.loads((ck.private(f"v2ax{seed}allspeech")/f"talk_{j:02d}.json").read_bytes())
                for line in result["cases"]:
                    item=expected[line["slot"]]
                    assert item["value"]==line["value"]
                    assert item["image" if line["label"]=="drawing" else "name"]==line["parent"]["answer"]
            ck.record(folder/f"talk_{j:02d}.json",result)
            for z in result["cases"]:
                v=totals[z["label"]]
                v[0]+=1
                v[1]+=int(z["parent"]["answer"]==z["wanted"])
                v[2]+=int(z["current"]["answer"]==z["wanted"])
                v[3]+=int(bool(z["current"]["steps"]))
            if j%4==3:
                print(j+1,"practice",totals["practice"],round(time.perf_counter()-start,2),flush=True)
        info=dict(groups=groups,origin=cross.SEED if familiar else ORIGIN,proof=six.fingerprint(groups),totals=totals)
        print(totals,flush=True)
    ck.record(folder/"preface_exam.json",dict(**meta,**info,seconds=time.perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--task",required=True,choices=("original","fresh","six","replay"))
    cli.add_argument("--previous")
    run(cli.parse_args())
