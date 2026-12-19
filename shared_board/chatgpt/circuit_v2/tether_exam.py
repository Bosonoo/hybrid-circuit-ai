"""Does a remembered question direct a whole utterance from a common prior state?"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import defer_cell as d
import defer_live as dl
from fit_mature import parent_check
from initiate import erase,mismatch
import preface_exam as pe
import quill_world as q
import recall_test as r
import release
import shunt_exam as sh
from signet import Signet
import signet_exam as se
import six_test as six
from tether import Tether,K
from thread_test import decoded
import thread_world as w
from trainer import now


ORIGIN=21770143


def exchange(before,role,other):
    key=before.lkey.clone()
    pairs=[w.ROLES.index(x) for x in (role,other)]
    for base in (d.t.PREVIOUS,d.BASE):
        part=key[:,base:base+d.t.CONTACTS].view(-1,K,d.t.SITES,d.t.VOCAB)
        part[:,pairs]=part[:,pairs[::-1]]
    return before._replace(lkey=key)


def fresh():
    seen={x for _,_,values in w.practice()+w.held() for x in values}
    seen.update(x for g in se.histories() for k in ("old","new") for x in g[k])
    seen.update(x for g in sh.multi() for k in "abcde" for x in g[k])
    seen.update(x for g in pe.fresh() for x in g["values"])
    seen.update(x for g in dl.generate() for k in ("old","new") for x in g[k])
    unseen=q.catalog()[1]
    assert len(unseen)>=12
    for j,(first,size,values) in enumerate(w.examples(ORIGIN,(4,7),16,sorted(seen))):
        assert not seen.intersection(values)
        seen.update(values)
        second=w.ROLES[(j//2+1)%K]
        unknown=w.ROLES[(j//2+2)%K]
        names=[values[:8],values[8:]]
        image,draw=q.picture(unseen[j])
        cup,where=q.ball(("left","middle","right")[j%3])
        yield dict(index=j,roles=[first,second],unknown=unknown,size=size,names=names,
              image=image,draw=draw,cup=cup,where=where)


def read_three(core,original,start,prompt,role):
    # An examiner varies the circuit, never the contents of a trial.
    parent=dl.stamp(start)
    labels=(prompt if isinstance(prompt,list) else [prompt]*len(start.lkey))
    assert len(set(labels))==1
    visible=[]
    def probe(layer,args,outputs):
        visible.append(outputs[1][:,0].detach().clone())
    handle=core.hold.register_forward_hook(probe)
    try:
        _,answers,watch=dl.watched(core,start,role,prompt)
    finally:
        handle.remove()
    levels=torch.stack(visible,1)
    taps=watch.read()
    _,prior,base=dl.watched(original,start,role,prompt)
    saved=core.hold.response.clone()
    core.hold.response.copy_(saved.roll(1,0))
    try:
        _,wrong,rot=dl.watched(core,start,role,prompt)
    finally:
        core.hold.response.copy_(saved)
    assert dl.stamp(start)==parent
    prior_taps=base.read()
    rot_taps=rot.read()
    out=[]
    for i,now in enumerate(answers):
        bound=len("Q: "+labels[i]+"\nA: ")+len(now)+1
        out.append(dict(parent=prior[i],retained=now,rotated=wrong[i],
               changed=taps[i]["forbidden"],base_changed=prior_taps[i]["forbidden"],
               rotated_changed=rot_taps[i]["forbidden"],pulses=int((levels[i,:bound]>0.).sum()),
               divergence=mismatch(now,prior[i])))
    return out


def conversation(source,root,core,original,pack,j):
    def observe(net,state,results):
        question=results[0]["question"]
        assert all(z["question"]==question for z in results)
        trials=read_three(net,original,state,question,pack["role"])
        assert all(x["retained"]==z["answer"] for x,z in zip(trials,results,strict=True))
        for z,x in zip(results,trials,strict=True):
            z["match"]=x
        se.observe(j,"signet",root,source)(net,state,results)
    prompt="Tell me my "+pack["role"]+"'s name."
    return dl.exercise(core,pack,prompt=prompt,observe=observe)


def history(core,original,g):
    a,b=g["roles"]
    st,hello=r.turn(core,core.initial(8),q.PREFIX[0])
    intro=[]
    for i,z in enumerate(g["roles"]):
        lesson=q.tell(g["names"][i],z,(g["index"]+i)%2)
        st,said,observed=dl.watched(core,st,z,[x for x,y in lesson],allow=True)
        intro.append(dict(said=said,wanted=[y for x,y in lesson],trace=observed.read()))
    st,art,art_log=dl.watched(core,st,a,g["image"][0])
    st,cup,cup_log=dl.watched(core,st,a,g["cup"][0])
    stamp=dl.stamp(st)
    switched=exchange(st,a,b)
    assert ck.differences(st,exchange(switched,a,b))==0.
    marks=[]
    def evaluate(kind,source,role,prompt,wanted):
        actual=read_three(core,original,source,prompt,role)
        for i,(z,correct) in enumerate(zip(actual,wanted,strict=True)):
            marks.append(dict(test=kind,role=role,i=i,prompt=prompt,wanted=correct,
                        miss=mismatch(z["retained"],correct),**z))
    for i,role in enumerate(g["roles"]):
        item=q.question(g["names"][i],role,(g["index"]+i)%2)
        practice=item[0][0]
        tell="Tell me my "+role+"'s name."
        remind="Remind me of my "+role+"'s name."
        answers=[v for _,v in item]
        for key,prompt in (("practice",practice),("tell",tell),("remind",remind)):
            evaluate(key,st,role,prompt,answers)
        evaluate("exchange",switched,role,tell,[v for _,v in q.question(g["names"][1-i],role)])
        evaluate("erase",erase(st,role),role,tell,[pe.UNKNOWN]*8)
        evaluate("age",st,role,"What is my "+role+"'s age?",[pe.UNKNOWN]*8)
    name=g["unknown"]
    evaluate("absent",st,name,q.question([""],name)[0][0],[pe.UNKNOWN]*8)
    evaluate("picture",st,a,g["draw"][0],[g["draw"][1]]*8)
    evaluate("cup",st,a,g["where"][0],[g["where"][1]]*8)
    assert dl.stamp(st)==stamp and len(marks)==120
    return dict(cases=marks,hello=hello,intro=intro,art=art,art_log=art_log.read(),
             cup=cup,cup_log=cup_log.read(),stored=[decoded(st,r) for r in (a,b)],before=stamp)


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    meta=parent_check(o.checkpoint,"tether.json")
    core,_=assembly.load(o.checkpoint,"cpu")
    assert type(core) is Tether
    seed=core.core.seed
    assert meta["seed"]==seed
    parent=parent_check(meta["parent"],"signet.json")
    assert parent["sha256"]==meta["source"] and parent["seed"]==seed
    root=ck.private(o.name)
    root.mkdir(exist_ok=False)
    record=dict(seed=seed,task=o.task,parent=meta["source"],method="tether",checkpoint=o.checkpoint,
                sha256=meta["sha256"],os_input=False,usd=0.,updates=0,device="cpu")
    ck.record(root/"settings.json",dict(**record,previous=o.previous,at=now(),sources=ck.source()))
    if o.task=="replay":
        assert o.previous
        return se.replay(root,core.core,record,o.previous)
    assert not o.previous
    original,_=assembly.load(meta["parent"],"cpu")
    assert type(original) is Signet
    talk=o.task=="talk"
    test=list(se.histories() if talk else fresh())
    then=time.perf_counter()
    for j,group in enumerate(test):
        if talk:
            row=conversation(record,root,core.core,original.core,group,j)
        else:
            row=history(core.core,original.core,group)
        ck.record(root/f"{o.task}_{j}.json",row)
        marks=[z["match"] if talk else z for z in row["cases"]]
        print(seed,o.task,j,len(marks),*(sum(x[k]==z["wanted"] for x,z in zip(marks,row["cases"],strict=True))
                  for k in ("parent","retained","rotated")),round(time.perf_counter()-then,2),flush=True)
    ck.record(root/"exam.json",dict(**record,origin=se.ORIGIN if talk else ORIGIN,proof=six.fingerprint(test),
                                    cases=test,seconds=time.perf_counter()-then))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--task",choices=("talk","fresh","replay"),required=True)
    cli.add_argument("--previous")
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
