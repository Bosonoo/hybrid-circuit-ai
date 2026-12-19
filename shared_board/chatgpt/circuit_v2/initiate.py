"""Diagnostic intervention only. Forced letters never count as V2 speech."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord
import accord_exam as a
import assembly
import checkpoint as ck
import crosstalk as cross
import defer_cell as c
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
import thread_world as w
from trainer import now


def erase(state,role):
    i=w.ROLES.index(role)*c.t.SITES*c.t.VOCAB
    key=state.lkey.clone()
    n=c.t.SITES*c.t.VOCAB
    for start in c.t.PREVIOUS,c.BASE:
        key[:,start+i:start+i+n]=0.
    return state._replace(lkey=key)


def mismatch(answer,desired):
    return next((j for j,(x,y) in enumerate(itertools.zip_longest(answer,desired)) if x!=y),None)


def answer(core,state,scores,target,count):
    """One prefix is forced in each diagnostic branch after the same question."""
    alphabet=release.legacy().dw
    codes=torch.tensor([alphabet.encode(v).tolist() for v in target])
    assert 0<=count<codes.shape[1]
    batch=len(scores)
    recorder=cross.Contact(core,False)
    outcomes=[]
    active=torch.ones(batch,dtype=torch.bool)
    try:
        for j in range(r.CAP+1):
            letter=scores.argmax(1) if j<r.CAP else torch.zeros(batch,dtype=torch.long)
            if j<count:
                letter=codes[:,j]
            letter=letter*active
            outcomes.append(letter)
            next_state,y,_=a.letter(core,state,letter[:,None])
            state=r.select(state,next_state,active)
            scores=y[:,-1]
            active=active & (letter!=0)
            if not bool(active.any()):
                break
    finally:
        recorder.close()
    strings=[alphabet.decode(z[:z.index(0)]) for z in torch.stack(outcomes,1).tolist()]
    voltages=torch.stack(recorder.observations,1)
    records=[]
    for i,reply in enumerate(strings):
        part=voltages[i,:len(reply)+1]
        events=[]
        for t in (part[:,0]>.45).nonzero().flatten().tolist():
            peak,code=part[t].tolist()
            events.append(dict(step=t,peak=peak,read=code>=6,role=w.ROLES[int(code)%6]))
        assert reply[:count]==target[i][:count]
        records.append(dict(text=reply,first_error=mismatch(reply,target[i]),forced=count,openings=events))
    return records


def inspect(core,state,questions,answers,role,size):
    recorder=cross.Contact(core,False)
    try:
        ready,y,_=a.letter(core,state,r.encode(questions))
    finally:
        recorder.close()
    monitor=torch.stack(recorder.observations,1)
    score=y[:,-1]
    first=score.argmax(1).tolist()
    assert all(len(x)==len(answers[0]) for x in answers)
    full=len(answers[0])-size-1
    assert full>1 and all(x[-size-1:-1].isalpha() for x in answers)
    snapshot=type(ready)(*(v.clone() for v in ready))
    parts={}
    for label,n in zip(("free","one","lead"),(0,1,full),strict=True):
        parts[label]=answer(core,ready,score,answers,n)
        assert ck.differences(ready,snapshot)==0.
    dw=release.legacy().dw
    code=int(dw.encode(answers[0])[0])
    readings=[]
    for i in range(len(answers)):
        assert all(v["text"] is not None for v in (parts[k][i] for k in parts))
        mv=monitor[i]
        readings.append(dict(start=first[i],wanted=code,top=float(score[i,first[i]]),
             lead_voltage=float(score[i,code]),margin=float(score[i,code]-score[i].max()),
             prompt=mv.tolist(),role=role,**{label:x[i] for label,x in parts.items()}))
    return readings


def scene(core,group,refs):
    values=group["values"]
    role=group["role"]
    lesson=q.tell(values,role,group["form"])
    ask=q.question(values,role,1-group["form"])
    state,_=r.turn(core,core.initial(cross.N),q.PREFIX[0])
    state,ack=r.turn(core,state,[p for p,_ in lesson])
    state,_=r.turn(core,state,group["picture"])
    masked=erase(state,role)
    decoded=a.tt.decoded(state,role)
    trials=[]
    for initial in (state,masked):
        trials.append(inspect(core,initial,[p for p,_ in ask],[v for _,v in ask],role,group["size"]))
    tables=[]
    for i,item in enumerate(refs):
        assert (item["value"],item["role"],item["wanted"],item["stored"],item["ack"],item["name"])==(
            values[i],role,ask[i][1],decoded[i],ack[i],trials[0][i]["free"]["text"])
        tables.append(dict(**item,intact=trials[0][i],erased=trials[1][i]))
    return tables


@torch.no_grad()
def run(a0):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    meta=parent_check(a0.checkpoint,"accord_all.json")
    net,_=assembly.load(a0.checkpoint,"cpu")
    assert type(net) is accord.Accord and net.core.seed==meta["seed"]
    prior=ck.private(f"v2ax{meta['seed']}allspeech")
    report=json.loads((prior/"exam.json").read_bytes())
    deck=list(cross.deck())
    assert report["sha256"]==meta["sha256"] and report["proof"]==a.six.fingerprint(deck)
    path=ck.private(a0.name)
    path.mkdir(exist_ok=False)
    settings=dict(seed=meta["seed"],checkpoint=a0.checkpoint,sha256=meta["sha256"],proof=report["proof"],
                  source=prior.name,at=now(),updates=0,os_input=False,device="cpu",usd=0.)
    ck.record(path/"settings.json",dict(**settings,sources=ck.source()))
    total=[]
    for i,group in enumerate(deck):
        f=f"talk_{i:02d}.json"
        records=scene(net.core,group,json.loads((prior/f).read_bytes()))
        ck.record(path/f,records)
        total.extend(records)
        if i%4==3:
            print(i+1,round(time.perf_counter()-start,2),flush=True)
    summary={f"{m}_{k}":sum(z[m][k]["text"]==z["wanted"] for z in total)
             for m in ("intact","erased") for k in ("free","one","lead")}
    assert len(total)==96 and summary["intact_free"]==report["names"]
    ck.record(path/"initiate.json",dict(**settings,**summary,n=len(total),seconds=time.perf_counter()-start))
    print(summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
