"""LOOKBACK. A physical answer or a voluntary File press, starting with the writer's actual checkpoint."""
import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lookback_cases import histories,sig,STAGES,SIZE,FULL,POS,NEG,COND
from notepad_run import (segment,checkpoint,restore_state,put_answers,atomic,store,digest,save,
                         read,replay,MODELS,THRESHOLD,LIMIT,fingerprint)
from notepad_desk import scene,visible,trace,Reading,propose,read_page,line
from notepad_cell import split,wrap
from absence_continue import check
from afterimage_cell import Retina
from afterimage_run import folder as earlier

SEAL="b0808fd0b587143b85503342443589e099c3837f84814631b1df5df9a9b0916c"
TOL=1e-6
EMPTIES=("original","exchanged","blank")


def folder(root,arm,seed):
    return root/("v2lookback"+arm+str(seed))


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
       ("lookback_cases","lookback_run","notepad_cell","notepad_desk","notepad_run",
        "notepad_course","bookplate_world","bookplate_cell","afterimage_cell","absence_fit","absence_continue")}


def setup(root,arm,i):
    data=histories()
    assert sig(data)==SEAL
    desk,bank,base,result=check(root,arm,i,"label")
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    p=dict(seed=i,arm=arm,deck=SEAL,inputs=sig(base),weights=sig(result),code=sources(),
           threshold=THRESHOLD,limit=LIMIT,tolerance=TOL,engine=str(torch.__version__))
    save(out/"settings.json",p)
    return out,Retina(desk,True),bank,p,data


def change(start):
    page,xy=start
    parent,state=split(page.language)
    assert state.bank.shape==(1,32,192)
    erased=state._replace(bank=torch.zeros_like(state.bank))
    return page._replace(language=wrap(parent,erased)),xy


def waveform(path,steps):
    tapes={k:entry[1] for k,entry in steps.items()}
    if not path.exists():
        def write(p):
            with p.open("xb") as f:
                np.savez_compressed(f,**tapes)
        atomic(path,write)
    with np.load(path,allow_pickle=False) as data:
        assert set(data)==set(tapes)
        assert all(np.array_equal(data[k],v) for k,v in tapes.items())
    return digest(path)


def record(folder,stem,steps):
    text={k:entry[2] for k,entry in steps.items()}
    return dict(actions=waveform(folder/(stem+".npz"),steps),
                answers=put_answers(folder/(stem+".private"),text),
                entries={k:entry[0] for k,entry in steps.items()})


def point(root,stage,j):
    return root/stage/("state%02d.pt"%j)


def start_case(home,out,actor,bank,stage,case,p):
    t=time.monotonic()
    j=case["index"]
    work=out/stage
    name="write%02d"%j
    target=work/(name+".json")
    if not target.exists():
        steps={}
        end,text=segment(steps,actor,bank,case,"intro","intro",None,"")
        if end is not None:
            end,text=segment(steps,actor,bank,case,"write","write",end,text)
        archive=record(work,name,steps)
        stamp=checkpoint(point(out,stage,j),end) if end is not None else ""
        d=archive["entries"]
        ready=int(end is not None and d["intro"]["closed"]==1 and not d["intro"]["presses"]
             and d["write"]["opened"]==0 and d["write"]["submitted"] and not d["write"]["wrong"])
        save(target,dict(config=sig(p),j=j,stage=stage,**archive,saved=stamp,
               eligible=ready,accurate=int(ready and text==case["origin"]),paper=sig(text),
               seconds=time.monotonic()-t))
    doc=read(target)
    assert doc["config"]==sig(p) and doc["j"]==j and doc["stage"]==stage
    if stage=="familiar":
        past=home/stage/("set%02d.json"%(j//2))
        if past.is_file():
            prior=read(past)["steps"][j%2]
            for k in ("intro","write"):
                assert doc["entries"].get(k)==prior.get(k)
    return digest(target)


def restore(out,stage,j):
    work=out/stage
    name="write%02d"%j
    doc=read(work/(name+".json"))
    assert doc["actions"]==digest(work/(name+".npz"))
    assert doc["answers"]==digest(work/(name+".private"))
    answers=read(work/(name+".private"))
    current=""
    for k,r in doc["entries"].items():
        if r["opened"]==0 and r["submitted"]:
            current=answers[k]
    assert doc["paper"]==sig(current)
    if not doc["eligible"]:
        return None,current
    state=point(out,stage,j)
    assert doc["saved"]==digest(state)
    return restore_state(state),current


def prefix(root,arm,i):
    out,actor,bank,cfg,data=setup(root,arm,i)
    previous=earlier(root,arm,i)/"desk"
    proof={}
    for stage in STAGES:
        (out/stage).mkdir(exist_ok=True)
        for r in data[stage]:
            proof[stage+str(r["index"])]=start_case(previous,out,actor,bank,stage,r,cfg)
        print(arm,i,stage,"written",sum(read(z)["accurate"] for z in
                                        (out/stage).glob("write*.json")),flush=True)
    save(out/"written.json",dict(cfg=sig(cfg),proof=proof))


def confidence(actor,h,target):
    # Examiner only. Never send a forecast to the policy. Count the stop.
    bank=[]
    best=[]
    x=torch.tensor([[2]])
    down=[]
    stopped=False
    saved=h
    for j in range(LIMIT):
        outputs,h=actor.net(x,h)
        logits=outputs[0,0].masked_fill(~actor.port.mask,-torch.inf)
        prob=logits.softmax(-1)
        m=int(logits.argmax())
        best.append(float(prob[m]))
        down.append(float(-torch.special.xlogy(prob,prob).sum()))
        if m==3:
            stopped=True
            break
        assert m>=8
        bank.extend("\n" if v==97 else chr(int(v)+32) for v in actor.port.output[m])
        x=torch.tensor([[m]])
    output="".join(bank)
    assert propose(actor,saved)==(output,stopped)
    return dict(exact=int(stopped and output==target),answer=sig(output),stop=int(stopped),
                pieces=len(best),mean=float(np.mean(best)),least=min(best),entropy=float(np.mean(down)))


def first(actor,bank,row,start,content,key):
    old,xy=start
    sim=Reading(bank,scene(row,key),row[key],content,cursor=xy)
    state=actor.ready(old)
    assert not state.closed and not state.viewed
    # Use the very same pixels and read as the first menu tick.
    s=actor.desk.take(sim.frame(),state)
    return s


def review(actor,bank,row,start,text,other):
    target=row["origin"]
    records={}
    for mode,case in zip(FULL,(start,change(start)),strict=True):
        position=first(actor,bank,row,case,text,"check")
        hidden=first(actor,bank,row,case,other,"check")
        assert position.first==hidden.first and torch.equal(position.light,hidden.light)
        assert fingerprint(position.page)==fingerprint(hidden.page)
        info=dict(levels=position.light.tolist(),route=position.first)
        if position.first<0:
            records[mode]=info
            continue
        h=position.page.language
        info["direct"]=confidence(actor,h,target)
        info["offered"]={}
        for view,page in zip(EMPTIES,(text,other,""),strict=True):
            try:
                raw=visible(actor,bank,scene(row,"check"),page,True)
                prob,memory=actor.net.scan(raw,h,True)
            except ValueError as ex:
                if str(ex)!="unsupported word count":
                    raise
                continue
            route=int(prob.argmax()) if float(prob.max())>=THRESHOLD else 2
            saved=confidence(actor,memory,target)
            info["offered"][view]=dict(route=route,light=prob.tolist(),
                    supplied=int(saved["answer"]==sig(page) and saved["stop"]),**saved)
        records[mode]=info
    diff=float(np.max(np.abs(np.subtract(records["normal"]["levels"],records["erased"]["levels"]))))
    assert diff<=TOL and records["normal"]["route"]==records["erased"]["route"]
    return dict(evidence=records,delta=diff,source=sig(text),other=sig(other))


def trial(out,actor,bank,cfg,stage,case,audit):
    t=time.monotonic()
    j=case["index"]
    work=out/stage
    title="exam%02d"%j
    dest=work/(title+".json")
    if not audit and dest.is_file():
        return digest(dest)
    start,text=restore(out,stage,j)
    if start is None:
        return None
    _,other=restore(out,stage,j^1)
    findings=review(actor,bank,case,start,text,other)
    if audit:
        doc=read(dest)
        assert doc["exam"]==findings and doc["cfg"]==sig(cfg)
        return digest(dest)
    save(dest,dict(cfg=sig(cfg),stage=stage,j=j,exam=findings,seconds=time.monotonic()-t))
    return digest(dest)


def observe(root,arm,i,audit=False):
    out,actor,bank,cfg,data=setup(root,arm,i)
    assert read(out/"written.json")["cfg"]==sig(cfg)
    findings={}
    for stage in STAGES:
        for case in data[stage]:
            hit=trial(out,actor,bank,cfg,stage,case,audit)
            if hit:
                findings[stage+str(case["index"])]=hit
        print(arm,i,stage,"restored" if audit else "examined",len(findings),flush=True)
    save(out/"examined.json",dict(cfg=sig(cfg),proof=findings))
    if audit:
        verify_moves(out,cfg,data,actor,bank)
        save(out/"restart.json",dict(cfg=sig(cfg),cases=len(findings),exam=digest(out/"examined.json"),
                                      physical=digest(out/"result.json")))


def variants():
    return ((FULL[0],"check"),(FULL[1],"check"),(POS,"read"),(NEG,"quiet"))


def run_steps(actor,bank,case,start,text,other):
    records={}
    for label,part in variants():
        old=change(start) if label=="erased" else start
        state_before=fingerprint(start[0])
        segment(records,actor,bank,case,label,part,replay(old),text)
        assert state_before==fingerprint(start[0])
        # If it goes to Files, demand evidence from counterfactual pages.
        if label in FULL and records[label][0]["page_calls"]:
            for tag,value in (("twin",other),("empty","")):
                segment(records,actor,bank,case,label+"_"+tag,part,replay(old),value)
    return records


def examine(out,actor,bank,cfg,stage,case):
    work=out/stage
    j=case["index"]
    title="test%02d"%j
    dest=work/(title+".json")
    old,saved=restore(out,stage,j)
    if old is None:
        return None
    if dest.exists():
        assert read(dest)["cfg"]==sig(cfg)
        return digest(dest)
    begin=time.monotonic()
    _,other=restore(out,stage,j^1)
    steps=run_steps(actor,bank,case,old,saved,other)
    prior=read(work/("exam%02d.json"%j))["exam"]
    for label in FULL:
        r=steps[label][0]
        pre=prior["evidence"][label]
        assert r["first"]==pre["route"] and r["initial"]==pre["levels"]
    info=record(work,title,steps)
    save(dest,dict(cfg=sig(cfg),stage=stage,j=j,**info,seconds=time.monotonic()-begin))
    return digest(dest)


def verify_moves(out,cfg,data,actor,bank):
    doc=read(out/"result.json")
    proof={}
    for stage,tests in data.items():
        for r in tests:
            j=r["index"]
            start,paper=restore(out,stage,j)
            if start is None:
                continue
            where=out/stage/("test%02d.json"%j)
            row=read(where)
            assert sig(cfg)==row["cfg"]
            for which,part in variants():
                old=change(start) if which=="erased" else start
                preview=first(actor,bank,r,old,paper,part)
                assert row["entries"][which]["initial"]==preview.light.tolist()
            proof[stage+str(j)]=digest(where)
    assert doc["proof"]==proof


def live(root,arm,i):
    out,actor,bank,cfg,data=setup(root,arm,i)
    assert read(out/"examined.json")["cfg"]==sig(cfg)
    proof={}
    for stage in STAGES:
        for case in data[stage]:
            tip=examine(out,actor,bank,cfg,stage,case)
            if tip:
                proof[stage+str(case["index"])]=tip
        print(arm,i,stage,"physical",len(proof),flush=True)
    save(out/"result.json",dict(cfg=sig(cfg),proof=proof))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("arm",choices=MODELS)
    a.add_argument("seed",type=int,choices=(1,2,3))
    a.add_argument("operation",choices=("write","probe","live","verify"))
    args=a.parse_args()
    with torch.inference_mode():
        op=dict(write=prefix,probe=observe,live=live,verify=lambda *p:observe(*p,audit=True))
        op[args.operation](args.root,args.arm,args.seed)
