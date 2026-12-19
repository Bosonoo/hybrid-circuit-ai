"""Frozen direct speech before the printed interrupted-visit exam.

The paired question and erasure see the identical answer prefix. No teacher
token is supplied during generation, the replay, or after the interruption.
"""
import argparse
import json
import sys
from pathlib import Path
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
import defer_live as dl
from fit_mature import parent_check
from initiate import erase
from postmark import Postmark
from postmark_test import subjects
import preface_exam
import quill_world as q
import recall_test as r
import release
from signet import Signet
from folio import Folio,inherited
import six_test as six
import thread_memory as t
import thread_world as w
from trainer import now
from visit_full import fp,read,write


ORIGIN=21630331
ENDINGS=(("true","It is true."),("story","It is a story."),
         ("real","This was real."),("fiction","This was fiction."),
         ("ahead","Go ahead."),("kidding","Just kidding."))


def histories():
    prior={z for _,_,v in w.practice()+w.held() for z in v}
    prior.update(x[k] for x in subjects() for k in ("before","after"))
    for test in (False,True):
        prior.update(x for p in six.panels(test) for g in list(p["names"].values())+[p["new"]] for x in g)
    prior.update(x for p in dl.generate() for key in ("old","new") for x in p[key])
    prior.update(x for group in preface_exam.fresh() for x in group["values"])
    for j,(role,size,values) in enumerate(w.examples(ORIGIN,[4],16,sorted(prior))):
        assert len(set(values))==16 and prior.isdisjoint(values) and size==4
        prior.update(values)
        old,new=values[:8],values[8:]
        first=[line for line,_ in q.tell(new,role,1-j%2,True)]
        cases=[dict(label=label,desired=i%2==0,lines=[base+" "+tail for base in first],
                    before=len("Q: "+first[0])) for i,(label,tail) in enumerate(ENDINGS)]
        yield dict(role=role,form=j%2,old=old,new=new,conditions=cases)


def remove(state,role,kind):
    if kind in ("signet","folio"):
        return erase(state,role)
    assert kind=="postmark"
    start=t.PREVIOUS+w.ROLES.index(role)*t.SITES*t.VOCAB
    key=state.lkey.clone()
    key[:,start:start+t.SITES*t.VOCAB]=0.
    return state._replace(lkey=key)


def generate(core,state,token,n):
    result=[]
    for _ in range(n):
        state,scores,top=ae.letter(core,state,token)
        nxt=scores[:,-1].argmax(-1,keepdim=True)
        result.append(dict(state=state,scores=scores,top=top,input=token,next=nxt))
        token=nxt
    return result


def pause(folder,model,state,rows,meta):
    # Independent examination from the untouched pre-question state. Store
    # after six consumed output symbols. The next ten come from its own state.
    ids=r.encode([p["question"] for p in rows])
    start,scores,_=ae.letter(model,state,ids)
    token=scores[:,-1].argmax(-1,keepdim=True)
    leading=generate(model,start,token,6)
    late=leading[-1]
    active=late["state"]
    word=late["next"]
    events=generate(model,active,word,10)
    ys=torch.cat([a["input"] for a in leading+events],1).tolist()
    dw=release.legacy().dw
    matches=[dw.decode(v)==p["answer"][:len(v)] for v,p in zip(ys,rows,strict=True)]
    item=write(folder,"answer",dict(state=active,token=word,events=events,source=meta["sha256"]))
    ck.record(folder/"cut.json",dict(file=item,sha256=fp(item),source=meta["sha256"],n=len(rows),
                      matched=sum(matches),ticks=10,received=6,initial=dl.stamp(state)))


def observe(group,kind,folder,meta):
    def compare(model,state,rows):
        start=dl.stamp(state)
        text=[p["question"] for p in rows]
        role=rows[0]["role"]
        assert len(set(text))==1 and len(rows)==48
        changed=remove(state,role,kind)
        _,answers=r.turn(model,changed,text,style="serial")
        for p,ans in zip(rows,answers,strict=True):
            p["cleared"]=ans
        assert start==dl.stamp(state)
        if group==0 and kind in ("signet","folio"):
            pause(folder,model,state,rows,meta)
    return compare


def replay(folder,model,meta,previous):
    ref=json.loads((ck.private(previous)/"cut.json").read_bytes())
    assert ref["sha256"]==fp(ref["file"])
    sample=read(ref["file"],"cpu")
    assert sample["source"]==meta["sha256"]==ref["source"]
    after=generate(model,sample["state"],sample["token"],ref["ticks"])
    gap=ck.differences(after,sample["events"])
    exact=all(torch.equal(a["next"],b["next"]) for a,b in zip(after,sample["events"],strict=True))
    passed=gap==0. and exact and ref["matched"]==ref["n"]==48
    ck.record(folder/"replay.json",dict(**meta,previous=previous,sha=ref["sha256"],gap=gap,exact=exact,
             trajectories=ref["matched"],ticks=ref["ticks"],passed=passed))
    print("Replay",gap,exact,ref["matched"],passed,flush=True)


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    net,state=assembly.load(o.checkpoint,"cpu")
    kind={Postmark:"postmark",Signet:"signet",Folio:"folio"}[type(net)]
    source=parent_check(o.checkpoint,kind+".json")
    if kind=="folio":
        inherited(source,parent_check)
    seed=net.core.seed
    assert source["seed"]==seed and state["config"]["stage"]=="rehearse_"+kind
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,method=kind,task=o.task,parent=source["source"],sha256=source["sha256"],
              checkpoint=o.checkpoint,device="cpu",os_input=False,usd=0.,updates=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source(),previous=o.previous))
    if o.task=="replay":
        assert kind in ("signet","folio") and o.previous
        return replay(folder,net.core,meta,o.previous)
    assert not o.previous
    start=time.perf_counter()
    if o.task=="six":
        assert kind in ("signet","folio")
        test=list(six.panels(True))
        info=dict(origin=six.FRESH,dock=source["dock_sha"])
        for j,group in enumerate(test):
            rows=six.examine(net.core,group)
            ck.record(folder/f"six_{j}.json",rows)
            print(seed,kind,j,group["changed"],round(time.perf_counter()-start,2),flush=True)
    else:
        test=list(histories())
        info=dict(origin=ORIGIN,cases=test)
        for j,group in enumerate(test):
            prompt="Tell me my "+group["role"]+"'s name."
            out=dl.exercise(net.core,group,prompt=prompt,observe=observe(j,kind,folder,meta))
            ck.record(folder/f"talk_{j}.json",out)
            print(seed,kind,j,group["role"],sum(y["answer"]==y["wanted"] for y in out["cases"]),
                  round(time.perf_counter()-start,2),flush=True)
    ck.record(folder/"signet_exam.json",dict(**meta,**info,proof=six.fingerprint(test),seconds=time.perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--task",required=True,choices=("talk","six","replay"))
    cli.add_argument("--name",required=True)
    cli.add_argument("--previous")
    run(cli.parse_args())
