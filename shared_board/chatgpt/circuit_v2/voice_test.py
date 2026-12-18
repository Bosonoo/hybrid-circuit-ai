"""Autonomous text continuations and matched omissions in a single frozen model."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from checks import retention
from fit_mature import parent_check
from letter_probe import alphabet
import quill_test as old
import recall_test as r
import release
from trainer import now
from visit_full import fp,read,write
from voice import Voice,VOCAB


BATCH=25


def data(folder,name):
    return json.loads((folder/(name+".json")).read_bytes())


def load(checkpoint):
    from follow import Follow
    net,d=assembly.load(checkpoint,"cpu")
    stage={Voice:"voice",Follow:"follow"}[type(net)]
    meta=parent_check(checkpoint,stage+".json")
    assert meta["seed"]==net.core.seed and d["config"]["stage"]==meta["stage"]=="rehearse_"+stage
    assert meta["source"]==fp(meta["checkpoint_parent"])
    course=checkpoint
    if stage=="follow":
        course=meta["checkpoint_parent"]
        original=parent_check(course,"voice.json")
        assert original["seed"]==net.core.seed and meta["dock_sha"]==original["source"]
        assert meta["dock"]==original["checkpoint_parent"]
    training=data(ck.locate(course).parent,"practice")
    train=set(training["practice"])
    assert train=={n for n,_,held in alphabet() if not held}
    assert training["teacher_digest"]==meta["teacher"]
    return net,d,meta


@contextmanager
def silence(net):
    # Disable just the new coupling, maintaining the full CFB transition.
    contacts=[net.eligible]
    if hasattr(net,"follow"):
        contacts.append(net.follow)
    previous=[(p,p.detach().clone()) for module in contacts for p in module.parameters()]
    for p,_ in previous:
        p.zero_()
    try:
        yield
    finally:
        for p,value in previous:
            p.copy_(value)


def continuation(model,start,visual):
    n=len(start.v4)
    seq=r.encode([r.QUESTION]*n)[:,:10]
    state=start
    steps=[]
    for part in seq.split(1,1):
        inp=F.one_hot(part,VOCAB).float() if visual else part
        state,logits,top=model(torch.zeros(n,1,160),state,inp,torch.ones_like(part,dtype=torch.bool))
        steps.append(dict(state=state,output=logits,top=top,decision=logits.argmax(2)))
    return steps


def bookmark(folder,net,source,start):
    item=write(folder,"state",dict(sha=source["sha256"],state=start,query=r.QUESTION))
    true=continuation(net,start,False)
    rail=continuation(net,start,True)
    delta=ck.differences(true,rail)
    assert delta<=1.e-6
    gold=write(folder,"steps",dict(steps=true))
    ck.record(folder/"cut.json",dict(state=item,digest=fp(item),steps=gold,proof=fp(gold),
                      visual_delta=delta,ticks=len(true),n=len(start.links)))


def repeat(net,folder,source):
    card=data(folder,"cut")
    assert fp(card["state"])==card["digest"] and fp(card["steps"])==card["proof"]
    item=read(card["state"],"cpu")
    assert item["sha"]==source["sha256"] and item["query"]==r.QUESTION
    other=read(card["steps"],"cpu")["steps"]
    now=continuation(net,item["state"],False)
    exact=all(torch.equal(z["decision"],w["decision"]) for z,w in zip(now,other,strict=True))
    gap=ck.differences(now,other)
    result,words=r.turn(net,item["state"],r.QUESTION)
    text=data(folder,"learned")["rows"][:card["n"]]
    same=words==[x["delayed"] for x in text]
    original=read(card["state"],"cpu")
    assert ck.differences(original,item)==0.
    assert len(now)==len(other)==10
    return dict(n=card["n"],steps=10,delta=gap,same=same,discrete=exact,
                visual=card["visual_delta"],passed=gap<=1.e-6 and exact and same,
                state=card["digest"],proof=card["proof"])


def episode(model,names,folder,source,first):
    n=len(names)
    others=names[1:]+names[:1]
    hello,greet=r.turn(model,model.initial(n),"Hello.")
    just,ack=r.turn(model,hello,r.hear(names))
    _,immediate=r.turn(model,just,r.QUESTION)
    picture,draw=r.turn(model,just,r.PICTURE)
    late,cup=r.turn(model,picture,r.CUP)
    if first:
        bookmark(folder,model,source,late)
    _,said=r.turn(model,late,r.QUESTION)
    _,borrowed=r.turn(model,late._replace(links=late.links.roll(-1,0)),r.QUESTION)
    amended,changed=r.turn(model,just,r.hear(others,True))
    scene,redraw=r.turn(model,amended,r.PICTURE)
    after,recup=r.turn(model,scene,r.CUP)
    _,corrected=r.turn(model,after,r.QUESTION)
    return [dict(name=name,other=others[i],wanted=r.wishes([name])[0],
             donor=r.wishes([others[i]])[0],expected=r.reply(name),revised=r.reply(others[i]),
             hello=greet[i],ack=ack[i],immediate=immediate[i],picture=draw[i],cup=cup[i],
             delayed=said[i],exchanged=borrowed[i],change=changed[i],redraw=redraw[i],
             recup=recup[i],corrected=corrected[i]) for i,name in enumerate(names)]


TARGET=dict(ack="expected",immediate="wanted",delayed="wanted",exchanged="donor",
                change="revised",corrected="donor")


def assess(model,source,folder,tag):
    tests=[name for name,_,held in alphabet() if held]
    assert len(tests)==125 and len(set(tests))==len(tests)
    cases=[]
    start=time.perf_counter()
    for k in range(0,len(tests),BATCH):
        subset=episode(model,tests[k:k+BATCH],folder,source,k==0 and tag=="learned")
        cases.extend(subset)
        print(tag,k+len(subset),[sum(z[a]==z[b] for z in subset) for a,b in TARGET.items()],
              round(time.perf_counter()-start,1),flush=True)
        ck.record(folder/(tag+"_batch"+str(k//BATCH)+".json"),subset)
    counts={a:sum(z[a]==z[b] for z in cases) for a,b in TARGET.items()}
    table=dict(rows=cases,n=len(cases),totals=counts,seconds=time.perf_counter()-start)
    ck.record(folder/(tag+".json"),table)
    return table


def original_test(net,folder,source):
    seed=source["seed"]
    previous=ck.private("v2nibtest"+str(seed))
    assert data(previous,"settings")["digest"]["parent"]==source.get("dock_sha",source["source"])
    old_short=data(previous,"parent_short")
    base=data(previous,"parent_fixture")
    expected=json.loads((release.HOME/"release.json").read_bytes())["fixtures"][seed-1]["wanted"]
    fresh=retention(net,seed)
    fresh.update(good=[x==y for x,y in zip(fresh["answers"],expected,strict=True)])
    lost=[i for i,(a,b) in enumerate(zip(base["good"],fresh["good"],strict=True)) if a and not b]
    ck.record(folder/"fixture.json",dict(before=base,after=fresh,lost=lost))
    short=old.examine(net.core,"short")
    changes=[]
    for a,b in zip(old_short["rows"],short["rows"],strict=True):
        assert all(a[k]==b[k] for k in ("name","part","test","wanted","prompt"))
        if a["answer"]!=b["answer"]:
            changes.append(dict(part=b["part"],name=b["name"],test=b["test"],old=a["answer"],
                           new=b["answer"],lost=a["exact"] and not b["exact"],gain=b["exact"]))
    losses=[z for z in changes if z["lost"]]
    ck.record(folder/"retell.json",dict(**short,changes=changes))
    return dict(fixture=fresh["correct"],lost=lost,changed=len(changes),missed=len(losses),
        drawings=sum(z["test"].endswith(("drawing","describe")) for z in losses),
        familiar=sum(z["part"]=="familiar" for z in losses))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    net,d,source=load(a.checkpoint)
    before=time.perf_counter()
    seed=source["seed"]
    parent=ck.private("v2letter"+str(seed))
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(checkpoint=a.checkpoint,sha256=source["sha256"],seed=seed,
        updates=0,batch=BATCH,os_input=False,usd=0.,device="cpu",privileged="direct characters")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    if a.previous:
        prev=ck.private(a.previous)
        assert data(prev,"settings")["sha256"]==source["sha256"]
        result=repeat(net.core,prev,source)
        ck.record(folder/"replay.json",dict(**meta,**result,previous=a.previous,seconds=time.perf_counter()-before))
        print("replay",result,flush=True)
        assert result["passed"]
        return
    # No access to archived replies while producing the two test sequences.
    first=assess(net.core,source,folder,"learned")
    with silence(net.core):
        other=assess(net.core,source,folder,"cutoff")
    assert all(torch.equal(net.state_dict()[k],v) for k,v in d["model"].items())
    original=original_test(net,folder,source)
    assert data(parent,"letter")["sha256"]==source.get("dock_sha",source["source"])
    earlier={t["name"]:t for t in data(parent,"replies") if t["held"]}
    bypass=sum(all(x[k]==earlier[x["name"]][e] for k,e in
                   (("ack","own"),("immediate","own_immediate"),("delayed","own_late")))
               for x in other["rows"])
    checks={k:v>=.9*len(earlier) for k,v in first["totals"].items()}
    checks.update(old=not original["lost"],drawings=not original["drawings"],
                  familiar=not original["familiar"],cutoff=bypass==len(earlier))
    result=dict(**meta,n=first["n"],learned=first["totals"],bypassed=other["totals"],match=bypass,
                 original=original,checks=checks,screen=all(checks.values()),seconds=time.perf_counter()-before)
    ck.record(folder/"score.json",result)
    print(seed,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--previous")
    run(p.parse_args())
