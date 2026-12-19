"""One running grammar, with and without isolating suffixes from early text layers."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import defer_live as live
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
from signet import Signet
import signet_exam as se
from shunt import Shunt,PauseAll
import six_test as six
from thread_test import decoded,remembered
import thread_world as w
from trainer import now


ORIGIN=21660149
CATEGORIES=("single","second","replace","cancel","confirm","joke")
ARMS={Signet:"signet",Shunt:"shunt",PauseAll:"pauseall"}


def multi():
    skip={x for _,_,g in w.practice()+w.held() for x in g}
    skip.update(x for p in se.histories() for key in ("old","new") for x in p[key])
    skip.update(x for p in live.generate() for key in ("old","new") for x in p[key])
    for k,(role,_,names) in enumerate(w.examples(ORIGIN,(4,),40,sorted(skip))):
        assert len(set(names))==40 and skip.isdisjoint(names)
        skip.update(names)
        other=w.ROLES[(k+1)%len(w.ROLES)]
        a,b,c,d,e=[names[i:i+8] for i in range(0,len(names),8)]
        intro=[q.tell(a,role,k%2),q.tell(b,other,1-k%2)]
        first=q.tell(c,role,1-k%2,True)
        next_line=q.tell(d,other,k%2)
        again=q.tell(e,role,k%2,True)
        lines=[x for x,_ in first]
        tails=([""]*8,[" "+x for x,_ in next_line],[" "+x for x,_ in again],
               [" Cancel it. "+x for x,_ in next_line],[" Keep that."]*8,[" That was a joke."]*8)
        scope=[(c,b),(c,d),(e,b),(a,d),(c,b),(a,b)]
        cases=[]
        for label,tail,(x,y) in zip(CATEGORIES,tails,scope,strict=True):
            cases.append(dict(label=label,requests=[left+right for left,right in zip(lines,tail,strict=True)],
                  one=x,two=y,mutate=[x!=a,y!=b],before=3+len(lines[0])))
        yield dict(k=k,role=role,other=other,a=a,b=b,c=c,d=d,e=e,intro=intro,cases=cases)


def watch(model,state,block,case):
    """Observe changes in every committed word on every tick of the new line."""
    live_now=torch.ones(8,dtype=torch.bool)
    changed=torch.zeros(8,6,dtype=torch.bool)
    early=torch.zeros_like(live_now)
    invalid=torch.zeros_like(live_now)
    after=torch.zeros_like(live_now)
    tick=0
    prev=remembered(state)
    expected=4+len(case["requests"][0])
    contacts=torch.zeros(6,dtype=torch.bool)
    for role,take in zip([block["role"],block["other"]],case["mutate"],strict=True):
        contacts[w.ROLES.index(role)]=take
    proof=None

    def observe(layer,inputs,output):
        nonlocal tick,prev,proof
        tick+=1
        now=remembered(output[0])
        delta=(now!=prev).flatten(2).any(-1)&live_now[:,None]
        changed.logical_or_(delta)
        prev=now
        if tick==case["before"]:
            proof=live.stamp(output[0])
        if tick<expected:
            early.logical_or_(delta.any(1))
        if tick>expected:
            after.logical_or_(delta.any(1))
            live_now.logical_and_(inputs[2][:,0]!=0)
        invalid.logical_or_((delta&~contacts).any(1))
        if tick==expected:
            assert (inputs[2]==0).all()

    obs=model.register_forward_hook(observe)
    try:
        end,reply=r.turn(model,state,case["requests"],"serial")
    finally:
        obs.remove()
    assert not live_now.any() and proof
    report=[dict(early=bool(early[i]),invalid=bool(invalid[i]),after=bool(after[i]),
            changed=[w.ROLES[j] for j in range(6) if bool(changed[i,j])]) for i in range(8)]
    return end,reply,report,proof


def check_two(model,block):
    role,other=block["role"],block["other"]
    state,_=r.turn(model,model.initial(8),q.PREFIX[0])
    intro=[]
    for lines in block["intro"]:
        state,answer=r.turn(model,state,[x for x,_ in lines])
        intro.append(answer)
    before=[decoded(state,role),decoded(state,other)]
    pristine=live.stamp(state)
    rows=[]
    states=[]
    for item in block["cases"]:
        end,reply,events,proof=watch(model,state,block,item)
        assert live.stamp(state)==pristine
        states.append(end)
        for j,(answer,event) in enumerate(zip(reply,events,strict=True)):
            rows.append(dict(k=j,role=role,other=other,case=item["label"],prefix=proof,
                     request=item["requests"][j],reply=answer,expect=[item["one"][j],item["two"][j]],**event))
    assert len(set(x["prefix"] for x in rows))==1
    merged=type(state)(*(torch.cat(v,0) for v in zip(*states,strict=True)))
    for i,label in enumerate((role,other)):
        prompts=q.question([z["expect"][i] for z in rows],label,(block["k"]+i)%2)
        end,answers=r.turn(model,merged,[x for x,y in prompts])
        dif=(remembered(merged)!=remembered(end)).flatten(1).any(1)
        values=decoded(merged,label)
        for j,z in enumerate(rows):
            z["ask"+str(i)]=dict(heard=prompts[j][0],wanted=prompts[j][1],
                 bank=values[j],answer=answers[j],changed=bool(dif[j]))
    return dict(intro=intro,before=before,rows=rows)


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    net,cfg=assembly.load(o.checkpoint,"cpu")
    kind=ARMS[type(net)]
    tag=parent_check(o.checkpoint,kind+".json")
    assert cfg["config"]["stage"]=="rehearse_"+kind
    seed=net.core.seed
    assert seed==tag["seed"]
    start=time.perf_counter()
    root=ck.private(o.name)
    root.mkdir(exist_ok=False)
    deck,origin={"live":(live.generate,live.ORIGIN),"talk":(se.histories,se.ORIGIN),"multi":(multi,ORIGIN)}[o.task]
    groups=list(deck())
    assert len(groups)==6
    meta=dict(seed=seed,task=o.task,method=kind,checkpoint=o.checkpoint,sha256=tag["sha256"],
        base=tag["sha256"] if kind=="signet" else tag["source"],
        device="cpu",usd=0.,os_input=False,updates=0,proof=six.fingerprint(groups),origin=origin,cases=groups)
    ck.record(root/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    for j,g in enumerate(groups):
        if o.task=="multi":
            trial=check_two(net.core,g)
            value=sum(all(p["ask"+str(i)]["wanted"]==p["ask"+str(i)]["answer"] for i in (0,1)) for p in trial["rows"])
        else:
            prompt="Tell me my "+g["role"]+"'s name." if o.task=="talk" else None
            trial=live.exercise(net.core,g,prompt=prompt,observe=se.observe(-1,"signet",root,meta))
            value=sum(p["said"]=="Okay, your "+p["role"]+"'s name is "+
                      (p["new"] if p["target"] else p["old"])+"." for p in trial["cases"])
        ck.record(root/f"{o.task}_{j}.json",trial)
        print(seed,kind,o.task,g["role"],value,round(time.perf_counter()-start,2),flush=True)
    ck.record(root/"shunt_exam.json",dict(**meta,seconds=time.perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--task",required=True,choices=("live","talk","multi"))
    run(cli.parse_args())
