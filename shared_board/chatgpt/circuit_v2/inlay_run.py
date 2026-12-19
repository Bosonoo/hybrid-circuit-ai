"""Causal comparison on a common, supplied passage. Do not score it as generation."""
from pathlib import Path
import argparse
import io
import json
import sys
import re
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from inlay_cases import TICKS,CONTROL,marker,FAMILIES,prompts,passage
from book_reply import load,where
from book_stream import digest
import release

BATCH=4


def fork(state,swap):
    # Each pair is adjacent. Switch the signed or row-based associations
    # only. No owner latches, emitting voltages or hidden teachers travel.
    active=state[-1]
    if not swap:
        return state
    assert active[0].size(1)==6144 and len(active[0])%2==0
    return state[:-1]+((active[0][torch.arange(len(active[0]))^1],*active[1:]),)


def copy_state(s):
    out=io.BytesIO()
    torch.save(s,out)
    out.seek(0)
    t=torch.load(out,map_location="cpu",weights_only=True)
    assert all(torch.equal(x,y) for a,b in zip(s,t,strict=True) for x,y in zip(a,b,strict=True))
    return t


def grade(model,logits,base,choices):
    # Only after the unaided generation. No candidate can become a reply.
    ix=torch.arange(len(logits)).repeat_interleave(2)
    logits=logits.index_select(0,ix)
    state=tuple(tuple(a.index_select(0,ix) for a in layer) for layer in base)
    width=max(map(len,choices))
    options=torch.tensor([u+[-1]*(width-len(u)) for u in choices])
    logp=torch.zeros(len(ix),dtype=torch.float64)
    for col in options.unbind(1):
        active=col>=0
        v=col.clamp_min(0)
        logp+=logits.double().log_softmax(-1).gather(1,v[:,None])[:,0]*active
        y,change=model.net(v[:,None],state)
        state=where(active,change,state)
        logits=y[:,0]
    assert logp.isfinite().all()
    return logp.reshape(-1,2).tolist()


def exam(model,prior,pairs,role,mode,repeat):
    q=[]
    for i,j in pairs:
        suffix=prompts(i,j)[1][role]
        ask=model.tokens(suffix[0]) if mode=="tell" else [3,1,*model.tokens(suffix[1]),3,2]
        q.append(ask)
    raw,_=model.generate(q,prior,limit=12)
    logits,s=model.advance(q,prior)
    if repeat:
        repeated,_=model.generate(q,copy_state(prior),limit=12)
        assert raw==repeated
    choices=[]
    for i,j in pairs:
        for name in FAMILIES[i][2:]:
            choices.append(model.tokens(" "+name) if mode=="tell" else model.tokens(name+".")+[3])
    evidence=grade(model,logits,s,choices)
    for row,(a,b),choice in zip(raw,evidence,logits.argmax(-1).tolist(),strict=True):
        row.update(score=[a,b],first=choice)
    return raw


@torch.inference_mode()
def probe(model,ids,swap,start):
    ledger=[]
    pairs=[(i,s) for i in range(start,start+BATCH) for s in range(2)]
    intro=[[0,1,*model.tokens(prompts(i,s)[0]),3,2] for i,s in pairs]
    _,state=model.advance(intro)
    k=0
    for depth in TICKS:
        assert depth>=k and depth<=len(ids)
        while k<depth:
            stop=min(depth,k+64)
            inp=torch.tensor(ids[k:stop])[None].expand(len(pairs),-1)
            _,state=model.net(inp,state)
            k=stop
        old=copy_state(state)
        for operation in (("intact","bank") if swap else ("intact",)):
            for mode in ("tell","follow"):
                for role in (0,1):
                    test=fork(state,operation=="bank")
                    repeat=depth==TICKS[-1] and operation=="intact" and role==0
                    results=exam(model,test,pairs,role,mode,repeat)
                    for (i,j),v in zip(pairs,results,strict=True):
                        ledger.append(dict(i=i,j=j,depth=depth,arm=operation,role=role,mode=mode,
                                           restarted=repeat,**v))
        assert all(torch.equal(x,y) for a,b in zip(state,old,strict=True) for x,y in zip(a,b,strict=True))
    return ledger


def measure(tag):
    if not re.fullmatch("(?:"+"|".join(CONTROL)+")(?:base|wide|large)[123]",tag):
        raise ValueError(tag)
    torch.set_num_threads(1)
    p,=release.HOME.glob("v2workspace*/"+tag+".f32")
    out=p.with_name("inlay_"+tag+".json")
    if out.exists():
        raise FileExistsError(tag)
    begin=time.monotonic()
    net=load(release.HOME,p)
    cfg=json.loads(p.with_suffix(".json").read_bytes())["plan"]["config"]
    swap=cfg["kind"] in ("rivet","drain","bind","pool")
    tests=marker()
    ids=net.tokens(passage())
    rows=[]
    for s in range(0,len(FAMILIES),BATCH):
        rows.extend(probe(net,ids,swap,s))
        print(tag,s,len(rows),round(time.monotonic()-begin,2),flush=True)
    total=time.monotonic()-begin
    result=dict(weights=digest(p),run=tag,suite=tests,rows=rows,seconds=total,actuated=False,
                updates=0,model=cfg["kind"],clock=TICKS,injected=True)
    tmp=out.with_suffix(".part")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
    tmp.rename(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("run")
    measure(cli.parse_args().run)
