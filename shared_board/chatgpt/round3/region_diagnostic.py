"""R3TRD. Counterfactual, privileged interventions on the frozen listener."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import Packet,think
from trail_report import bootstrap,N,DRAWS,RESULTS
from region_test import (Deck,BASE,FRESH,RESERVE,COUNTER,SALTS,NEW,ORDER,examination,reversal,
                         create,settings,save,checksum)

OLD=RESULTS/"R3TR"
FOLDER=RESULTS/"R3TRD"
TAGS=tuple(a+"PE"+s for s in "123" for a in "CG")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def alternatives(book,net,story,query):
    # Only two-name statements can receive help in operand selection.
    # All learned sensory currents and relative position cues still run.
    ids=story.tokens
    mark=(ids[...,:3].unsqueeze(-2)==book.spelling).all(-1).any(-1)&(ids[...,3]==0)
    two=mark.sum(-1,keepdim=True)==2
    assert two[:,3:].all() and not two[:,:3].any()
    bits={}
    for labelled in (False,True):
        def select(_,arg,raw):
            inject=8.*(2.*mark.float()-1.)
            return torch.where(two,inject,raw.squeeze(-1)).unsqueeze(-1)
        handle=net.control.soma.register_forward_hook(select) if labelled else None
        try:
            observed=net.observe(story)
        finally:
            if handle:
                handle.remove()
        st=net.observe(query,observed)
        for keep in (False,True):
            z=(st._replace(sensory=observed.sensory,conductance=observed.conductance)
               if keep else st)
            for fast in (False,True):
                mode="".join(str(int(v)) for v in (labelled,keep,fast))
                current=think(z._replace(rate=torch.ones_like(z.rate)) if fast else z,8)
                action=net.output(current).point.argmax(-1)
                strength=(current.charge.unsqueeze(-2) @ current.sensory.links[...,-1:]).mean((1,2,3))
                bits[mode]=torch.stack((action,100*strength),-1)
    return bits


@torch.inference_mode()
def trial(book,net,input,question,answer,reference):
    result={}
    for group in torch.arange(2*N).split(32):
        pick=lambda data:Packet(*(x[group] for x in data))
        parts=alternatives(book,net,pick(input),pick(question))
        for key,tensor in parts.items():
            result.setdefault(key,[]).append(tensor)
    summary={}
    for key,batches in result.items():
        action,current=torch.cat(batches).unbind(-1)
        digits=lambda x:"".join(map(str,x.int().tolist()))
        summary[key]=dict(correct=digits(action==answer),bound=digits(current>=50),
                          level=round(float(current.mean()),6),reject=digits(action==3))
    errors=sum(x!=y for x,y in zip(summary["000"]["correct"],reference,strict=True))
    return dict(cpu_raw_changes=errors,marks=summary)


def record():
    settings()
    models={tag:create(tag,"cpu") for tag in TAGS}
    past={tag:read(OLD/(tag+"_test.json")) for tag in TAGS}
    logs={tag:dict(tag=tag,checksum=checksum(net.control),cases=[]) for tag,net in models.items()}
    for f,(forms,salts) in enumerate(((BASE,SALTS),(FRESH,SALTS),(RESERVE,NEW),(COUNTER,ORDER))):
        book=Deck("cpu",True,forms)
        for salt in salts:
            if f==3:
                data,goal,signature=reversal(book,salt)
                history,question=[Packet(*(z[:,part] for z in data)) for part in
                                  (slice(None,-1),slice(-1,None))]
            else:
                exam=examination(book,salt,8,f)
                history,question,goal,signature=exam.story,exam.query,exam.point,exam.proof
            for tag,model in models.items():
                doc=past[tag]
                assert logs[tag]["checksum"]==doc["checksum"]
                if f==3:
                    ref,=[x for x in doc["order"] if x["salt"]==salt]
                    flags=ref["correct"]
                else:
                    ref,=[x for x in doc["panels"] if (x["fresh"],x["salt"],x["depth"],x["echo"])==
                          (f,salt,8,False)]
                    flags=ref["bits"]["p8"]
                assert ref["test"]==signature
                score=trial(book,model,history,question,goal,flags)
                logs[tag]["cases"].append(dict(fresh=f,salt=salt,test=signature,**score))
                save(FOLDER/(tag+".json"),logs[tag])
            print("replayed",f,salt,flush=True)


def report():
    rows=[]
    for tag in TAGS:
        d=read(FOLDER/(tag+".json"))
        old=read(OLD/(tag+"_test.json"))
        assert d["checksum"]==old["checksum"] and d["tag"]==tag
        prior={x["test"]:x["correct"] for x in old["order"]}
        prior.update({x["test"]:x["bits"]["p8"] for x in old["panels"]
                      if x["depth"]==8 and not x["echo"]})
        assert len(d["cases"])==8 and {x["test"] for x in d["cases"]}==set(prior)
        for z in d["cases"]:
            rates=z["marks"]
            check=sum(x!=y for x,y in zip(rates["000"]["correct"],prior[z["test"]],strict=True))
            assert check==z["cpu_raw_changes"]
            unpack=lambda raw:np.array([int(v) for v in raw],float).reshape(2,N)
            base=unpack(rates["000"]["correct"])
            sample=np.random.default_rng([53381,z["salt"]]).multinomial(N,np.full(N,1/N),size=DRAWS)
            for mode in sorted(rates):
                h,k,s=map(int,mode)
                q=rates[mode]
                good=unpack(q["correct"])
                vals=dict(individual=good.mean(0),both=good.min(0),
                          delivered=unpack(q["bound"]).mean(0),rejected=unpack(q["reject"]).mean(0),
                          gain=(good-base).mean(0),gain_pairs=good.min(0)-base.min(0))
                pct,ci=bootstrap(vals,sample)
                rows.append(dict(tag=tag,seed=tag[-1],family=tag[0],fresh=z["fresh"],salt=z["salt"],
                            hint=h,keep=k,full=s,changed=check,valid=int(check<=1),**pct,
                            level=q["level"],low=ci["gain"][0],high=ci["gain"][1],
                            low_pair=ci["gain_pairs"][0],high_pair=ci["gain_pairs"][1]))
    with (FOLDER/"per_panel.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("verified",len(rows),"worst outcome drift",max(q["changed"] for q in rows))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--report",action="store_true")
    if not ap.parse_args().report:
        record()
    report()
