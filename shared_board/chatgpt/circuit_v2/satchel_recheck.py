"""SATCHEL reset repeat. Discrete answers must still be identical.
The unchanged original runner documents the bitwise gate that stopped seed 1.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from satchel_run import (code, digest, store, replay, state_distance, variant,
                         gap, decode_batch, fitted, probe, arm_banks, contacts, panel_check)
from satchel_cases import (KEYS,QUESTIONS,FILLER,CAP,EPS,ARMSET,COMMON,PARTS,plan,stamp)


def collect(reader,mask,arm,attr,records):
    rows=plan(attr)
    items=[reader.tokens(r["text"]) for r in rows]
    assert all(8<=k<4096 for row in items for k in row)
    facts=[[0,1,*x,3] for x in items]
    _,s=reader.advance(facts)
    held=replay(s)
    banks=arm_banks(arm)
    neutral=reader.tokens(FILLER)
    assert len(neutral)>=48 and min(neutral)>=8
    _,a=contacts(reader,[2,*neutral,3],s)
    _,u=contacts(reader,[1,*neutral,3],s)
    if banks:
        assert state_distance(s[-banks:],a[-banks:])==0
    if banks==2:
        panel_check(reader,a,items)
        panel_check(reader,u,[neutral]*12)
    conditions=dict(now=s,reset=reader.net.initial(12),assistant=a,user=u)
    for alt in COMMON[4:]+(PARTS if banks==2 else ()):
        conditions[alt]=variant(u,s,banks,alt)
    for form,ask in enumerate(QUESTIONS[KEYS.index(attr)]):
        query=reader.tokens(ask)
        for key,prev in conditions.items():
            if key=="reset":
                assert all(torch.equal(z,z[0:1].expand_as(z)) for layer in prev for z in layer)
            head,final=contacts(reader,[1,*query,3,2],prev)
            if banks==2:
                if key=="swap":
                    prime=[items[z^1] for z in range(12)]
                elif key=="reset":
                    prime=[[]]*12
                else:
                    prime=[neutral]*12 if key in ("user","links") else items
                panel_check(reader,final,[p+query for p in prime])
            answers,_=decode_batch(reader,(head,final),mask,None,CAP,True)
            truth=[item["expected"] for item in rows]
            values=probe(reader,head,final,truth)
            g=gap(final)
            if key=="reset":
                assert max(g)<EPS and all(answers[0]==t for t in answers)
            rows_out=[]
            for j in range(12):
                keep=""
                if banks==2:
                    left=0 if key in ("reset","user","links") else len(items[j^int(key=="swap")])
                    keep=min(left,max(0,32-len(query)))
                rows_out.append(dict(greedy=answers[j],likelihood=values[j],gap=g[j//2],
                           kept=keep,told=len(items[j]),question=len(query),passage=len(neutral)))
            records[attr+str(form)+"_"+key]=rows_out
    assert state_distance(s,held)==0.


@torch.inference_mode()
def run(root,phase,arm,seed):
    assert phase=="prior" and arm=="fourballadlarge"
    choice=arm[:4]
    model=arm[4:]+str(seed)
    where=root/("v2satchel"+phase+arm+str(seed))
    where.mkdir(exist_ok=True)
    actor,port,proof=fitted(root,model,choice)
    cfg=dict(phase=phase,arm=arm,seed=seed,study=stamp(),code=code(),proof=proof,
             reset_repeat=digest(Path(__file__)))
    path=where/"result.json"
    if path.exists():
        assert json.loads(path.read_bytes())["settings"]==cfg
        return
    t=time.monotonic()
    records={}
    for attr in KEYS:
        collect(actor,port.mask,arm,attr,records)
        print(phase,arm,seed,attr,len(records),round(time.monotonic()-t,2),flush=True)
    raw=json.dumps(records,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    p=where/"rows.private"
    if p.exists():
        assert p.read_bytes()==raw
    else:
        with p.open("xb") as f:
            f.write(raw)
    store(path,dict(settings=cfg,seconds=time.monotonic()-t,
                    private=sha256(raw).hexdigest(),conditions=len(records),banks=arm_banks(arm)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("phase",choices=("prior","after"))
    cli.add_argument("arm",choices=ARMSET)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.phase,a.arm,a.seed)
