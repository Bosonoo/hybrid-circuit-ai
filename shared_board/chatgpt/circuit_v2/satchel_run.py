"""Test where a fact is lost. No access to target alternatives until after the first reply."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store
from carry_run import batch,change,flip,gap
from galley_run import state_distance,replay
from refrain_run import decode_batch
from refrain_load import fitted
from spindle_load import prepared
from satchel_cases import (KEYS,QUESTIONS,FILLER,CAP,EPS,ARMSET,COMMON,PARTS,plan,stamp)


def probe(reader,head,state,targets):
    # For each identical pair evaluate both alternatives to their normal
    # terminator. With same two alternatives tokenization bias cancels in
    # the difference of margins across the two histories.
    opts=[reader.tokens(target)+[3] for target in targets]
    candidates=[opts[j] for k in range(len(targets)) for j in (k,k^1)]
    coded=batch(candidates)
    assert coded.size(1)<=CAP
    expanded=change(state,lambda z:z.repeat_interleave(2,dim=0))
    after,_=reader.net(coded[:,:-1],expanded)
    y=torch.cat((head.repeat_interleave(2,dim=0)[:,None],after),1)
    scores=y.double().log_softmax(-1).gather(-1,coded.unsqueeze(-1)).squeeze(-1)
    valid=(coded>0)
    values=(scores*valid).sum(1).reshape(len(targets),2)
    assert torch.isfinite(values).all()
    return values.tolist()


def code():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("satchel_run","satchel_cases","carry_run","galley_run","refrain_load","spindle_load",
             "spindle_cases","refrain_run","refrain_cell","book_rivet","book_glint","book_pledge")}


def panel_check(reader,s,inputs):
    assert len(inputs)==12
    for seq,r in zip(inputs,s[-1][0].reshape(12,32,192),strict=True):
        amt=min(len(seq),32)
        if amt:
            assert torch.equal(r[-amt:,-96:],reader.net.grid[seq[-amt:]])
        if amt<32:
            assert not r[:32-amt].any()


def variant(state,kept,banks,kind):
    if kind not in ("restore","swap","links","panel"):
        raise ValueError("intervention")
    if kind in PARTS and banks!=2:
        raise ValueError("no panel")
    out=list(state)
    for j in range(-banks,0):
        if (kind=="links" and j==-1) or (kind=="panel" and j==-2):
            continue
        # Change just this matrix. Latches and last code remain at the
        # post-passage value. The final input on both branches was END.
        assert torch.equal(out[j][1],kept[j][1])
        data=kept[j][0]
        out[j]=(flip(data) if kind=="swap" else data,out[j][1])
    return tuple(out)


def arm_banks(arm):
    if arm not in ARMSET:
        raise ValueError("arm")
    return int("balladlarge" in arm)+int(arm[:4]!="bare")


def contacts(reader,words,state):
    inp=torch.tensor([words]*12,dtype=torch.long)
    out,s=reader.net(inp,state)
    return out[:,-1],s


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
                assert max(g)==0 and all(answers[0]==t for t in answers)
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
    assert phase=="prior" or (phase=="after" and arm in ARMSET[:-1])
    choice=arm[:4]
    model=arm[4:]+str(seed)
    where=root/("v2satchel"+phase+arm+str(seed))
    where.mkdir(exist_ok=True)
    actor,port,proof=(fitted if phase=="prior" else prepared)(root,model,choice)
    cfg=dict(phase=phase,arm=arm,seed=seed,study=stamp(),code=code(),proof=proof)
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
