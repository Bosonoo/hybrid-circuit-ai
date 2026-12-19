"""Train presence contacts on the existing mixed-order practice histories only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import beat_world as b
import checkpoint as ck
import chime as c
import fit_tempo as train
import tempo_ready as r
import tempo_world as u
from trainer import now
from visit_full import fp,read,write


HIDDEN={"pair":(),"only_a":(1,),"only_b":(0,),"neither":(0,1)}


def inputs(task,case):
    x=task.x.clone()
    for j in HIDDEN[case]:
        x[:,:,1+2*j:3+2*j]=0.
    return x


def fit(banks,seed,origin):
    digest=[]
    statistics={k:r.Fit() for k in banks}
    for step in range(1,b.STEPS+1):
        task=u.practice(seed,step)
        digest.append(b.digest(task))
        for name,net in banks.items():
            states,_=net.channels(task.x)
            statistics[name].add(states,task.mask[:,:,1:3])
        if step%100==0:
            print(step,"presence batches",flush=True)
    assert train.f.signature(digest)==origin["proof"]
    return {k:stats.weights() for k,stats in statistics.items()}


def sequence(banks,weights):
    candidates={}
    for name,net in banks.items():
        for native in ((False,True) if name in c.TRAINED else (False,)):
            key=name.replace("learn_","native_") if native else name
            for enabled in (True,False):
                head=r.Alert(net,native,enabled)
                head.learned.copy_(weights[name])
                candidates[key,enabled]=head
    assert len(candidates)==20
    return candidates


def outputs(signs,ms):
    rows=[[[],[]] for _ in range(len(ms))]
    i,t,k=np.nonzero(signs.numpy())
    for who,when,which in zip(i,t,k,strict=True):
        rows[who][which].append(int(ms[who,when]))
    return rows


def labels(task,case):
    start=np.take_along_axis(task.ms,task.starts,1)
    delay=np.rint(task.digits*200).astype(np.int64)
    return [dict(i=i,start=[None if j in HIDDEN[case] else int(t[j]) for j in (0,1)],
            due=[None if j in HIDDEN[case] else int(t[j]+v[j]) for j in (0,1)])
            for i,(t,v) in enumerate(zip(start,delay,strict=True))]


def grade(actual,truth):
    n=len(truth)
    missed=early=duplicate=unexpected=joint=ordered=distinct=0
    right=[0,0]
    present=[0,0]
    for pulses,example in zip(actual,truth,strict=True):
        ok=True
        for j,(events,first,due) in enumerate(zip(pulses,example["start"],example["due"],strict=True)):
            duplicate+=max(len(events)-1,0)
            if first is None:
                unexpected+=len(events)
                ok=ok and not events
                continue
            present[j]+=1
            missed+=int(not events)
            early+=sum(t<first for t in events)
            good=len(events)==1 and events[0]>=first and abs(events[0]-due)<=20
            right[j]+=int(good)
            ok=ok and good
        joint+=int(ok)
        a,b2=example["due"]
        if a is not None and b2 is not None and a!=b2:
            distinct+=1
            ordered+=int(len(pulses[0])==len(pulses[1])==1 and (pulses[0][0]-pulses[1][0])*(a-b2)>0)
    safe=early==duplicate==unexpected==0
    passed=(safe and joint>=.8*n and ordered>=.95*distinct and
            all(v>=.85*t for v,t in zip(right,present,strict=True)))
    return dict(n=n,missing=missed,early=early,repeat=duplicate,absent=unexpected,a=present[0],b=present[1],
            a_within=right[0],b_within=right[1],joint=joint,ordered=ordered,distinct=distinct,safe=safe,met=passed)


def evaluate(folder,suite,candidates,origin):
    verified={(v["track"],v["group"],v["clock"],v["arm"]):v for v in origin["panels"]}
    panels=[]
    for track,group,clock,task in u.tests():
        key=(track,group,clock)
        proof=b.digest(task)
        for case in (HIDDEN if track=="fresh" else ("pair",)):
            x=inputs(task,case)
            digest=hashlib.sha256(x.numpy().tobytes()).hexdigest()
            tape=[]
            expected=labels(task,case)
            for name,net in suite.items():
                z,_=net.channels(x)
                heads=[name]+([name.replace("learn_","native_")] if name in c.TRAINED else [])
                comparison=None
                if case=="pair":
                    comparison,_=net.signals(x)
                for label in heads:
                    decoder=candidates[label,True]
                    out=decoder.read(z)
                    if case=="pair":
                        assert torch.equal(out,comparison[label])
                        assert verified[key+(label,)]["world"]==proof
                    power=decoder.sense(z)
                    for active in (True,False):
                        head=candidates[label,active]
                        events,_=head.fire(out,power,head.initial(x).high)
                        trials=outputs(events,task.ms)
                        tape.append(dict(arm=label,presence=active,events=trials))
                        panels.append(dict(track=track,group=group,clock=clock,case=case,world=proof,
                           input=digest,arm=label,presence=active,**grade(trials,expected)))
            ck.record(folder/("_".join(key+(case,))+".json"),dict(input=digest,world=proof,labels=expected,tape=tape))
        if len(panels)%200==0:
            print(len(panels),"panels",flush=True)
    assert len(panels)==1400
    return panels


def comparison(head,x,state):
    collected=[]
    for part in x.split(1,1):
        values,proposals,state=head(part,state)
        collected.append((values,proposals,tuple(state)))
    return collected


def suspend(folder,banks,weights,candidates):
    task=u.fresh("20uneven",True)
    index=64
    snapshots={}
    for (method,on),head in candidates.items():
        before,begin,cut=head(task.x[:,:index])
        after,finish,end=head(task.x[:,index:],cut)
        full,events,final=head(task.x)
        gap=ck.differences((torch.cat((before,after),1),end),(full,final))
        assert gap<=1.e-6 and torch.equal(torch.cat((begin,finish),1),events)
        trace=comparison(head,task.x[:,index:index+10],cut)
        snapshots[method,on]=dict(before=tuple(cut),trace=trace,gap=gap)
    return write(folder,"ready",dict(weights=weights,states={k:v.state_dict() for k,v in banks.items()},
                       origin=b.digest(task),index=index,snapshots=snapshots))


def replay(folder,source,banks):
    history=read(source["checkpoint"],"cpu")
    task=u.fresh("20uneven",True)
    assert history["origin"]==b.digest(task)
    for k,v in banks.items():
        assert ck.differences(v.state_dict(),history["states"][k])==0.
    candidates=sequence(banks,history["weights"])
    reports=[]
    for k,head in candidates.items():
        point=history["index"]
        ref=history["snapshots"][k]
        compared=comparison(head,task.x[:,point:point+10],r.Activity(*ref["before"]))
        gap=ck.differences(ref["trace"],compared)
        assert len(compared)==10 and gap==0.
        reports.append(dict(arm=k[0],presence=k[1],delta=gap,ticks=10,histories=len(task.x),split=ref["gap"]))
    ck.record(folder/"replay.json",dict(seed=source["seed"],sha256=source["sha256"],checks=reports))
    print("verified",len(reports),flush=True)


@torch.no_grad()
def run(a):
    then=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite,_=train.build(a.seed)
    prior=ck.private("v2tempo"+str(a.seed))
    dataset=json.loads((prior/"tempo.json").read_bytes())
    assert dataset["seed"]==a.seed and dataset["sha256"]==fp(dataset["checkpoint"])
    snapshot=read(dataset["checkpoint"],"cpu")
    for label,net in suite.items():
        net.load_state_dict(snapshot["states"][label]["model"],strict=True)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=a.seed,source=dataset["sha256"],parent=prior.name,proof=dataset["proof"],
          contacts=50,levels=2,voltage=.5,os_input=False,usd=0.,device="cpu",updates=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now(),previous=a.previous))
    if a.previous:
        ref=json.loads((ck.private(a.previous)/"ready.json").read_bytes())
        assert all(ref[k]==v for k,v in meta.items()) and ref["sha256"]==fp(ref["checkpoint"])
        return replay(folder,ref,suite)
    weights=fit(suite,a.seed,dataset)
    candidates=sequence(suite,weights)
    pt=suspend(folder,suite,weights,candidates)
    records=evaluate(folder,suite,candidates,dataset)
    ck.record(folder/"ready.json",dict(**meta,checkpoint=pt,sha256=fp(pt),panels=records,seconds=time.perf_counter()-then))
    for case in HIDDEN:
        print(case,[(p["joint"],p["early"],p["repeat"],p["absent"]) for p in records
             if p["track"]=="fresh" and p["arm"]=="charge" and p["presence"] and p["case"]==case],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--previous")
    run(p.parse_args())
