"""Meter four ways to reply from the same state. CPU comparison in direct language."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_reply import where
from book_train import signature,store,digest
from quarters_run import stamp
from galley_run import replay,state_distance
from spindle_load import prepared
from tidemark_cell import respond,CAP,COUPLING,EPS,FLOOR
from tidemark_cases import N,LIMIT,material,prefix,DECKS,COUNTS,ARMS,ROUTES


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
             ("tidemark_cell","tidemark_run","tidemark_cases","quarters_run","quarters_cases",
              "rollcall_cases","satchel_cases","spindle_load","book_reply","book_rivet",
              "book_train","book_cell","book_scan","book_control","book_residual","book_pledge",
              "galley_run","ribbon_port")}


def config(arm,seed,proof,exam):
    return dict(arm=arm,seed=seed,proof=proof,exam=exam,code=source(),budget=CAP,rate=COUPLING,
             stop=EPS,pressure=FLOOR,limit=LIMIT,devices=0,width=N,cpu=str(torch.__version__),
             decks=list(DECKS),sizes=list(COUNTS),routes=list(ROUTES if arm==ARMS[0] else ("native",)))


def shift(j):
    # Different problem. For interrupted stories the two branches must never
    # share a timing estimate. That panel is explicitly repacked below.
    return (j%2+1)*4


def batches(name,rows):
    order=list(range(len(rows)))
    if name=="unfinished":
        # One of the eight questions per history at a time.
        order=[j for k in range(8) for j in range(k,len(rows),8)]
    for i in range(0,len(rows),N):
        block=order[i:i+N]
        assert len(block)==N
        ids=[rows[j]["group"] for j in block]
        for delta in (4,8):
            assert all(a!=b for a,b in zip(ids,ids[delta:]+ids[:delta]))
        yield block


def speak(net,mask,state,route,plan=None):
    # Spend exactly LIMIT opportunities on every lane. After stop all numerical
    # changes are discarded. The next dummy contact is silent END.
    pending=torch.full((N,1),2,dtype=torch.long)
    live=torch.ones(N,dtype=torch.bool)
    source_state=state
    saved=stamp(state)
    full=[]
    t=time.perf_counter()
    for j in range(LIMIT):
        if route=="native":
            logits,candidate=net(pending,state)
            logits=logits[:,0]
            reads=torch.zeros(N,dtype=torch.long)
        else:
            if route=="shuffled":
                quota=plan[j].roll(shift(j))
            elif route=="adaptive":
                quota=None
            else:
                quota=torch.full((N,),1 if route=="one" else CAP,dtype=torch.long)
            logits,candidate,reads=respond(net,pending,state,quota)
        assert torch.isfinite(logits).all()
        view=logits.masked_fill(~mask,-torch.inf)
        picked=view.argmax(-1)
        high=view.double().softmax(-1).amax(-1)
        banned=~mask[logits.argmax(-1)]
        full.append((picked,high,banned,live,reads))
        state=where(live,candidate,state)
        live=live&(picked!=3)
        pending=torch.where(live,picked,3)[:,None]
    seconds=time.perf_counter()-t
    assert saved==stamp(source_state)
    if route!="native":
        assert torch.equal(source_state[-1][0],state[-1][0])
    items,high,forbid,lives,charges=(torch.stack(q) for q in zip(*full,strict=True))
    if route=="shuffled":
        assert torch.equal(charges.sum(-1),plan.sum(-1))
    rec=[]
    for i in range(N):
        v=lives[:,i]
        rec.append(dict(ids=items[v,i].tolist(),confidence=high[v,i].tolist(),
                    raw=forbid[v,i].long().tolist(),charges=charges[:,i].tolist()))
    return rec,charges,state,seconds


@torch.inference_mode()
def measure(root,arm,i):
    saved,key=material(root)
    reader,port,proof=prepared(root,arm[4:]+str(i),"bare")
    folder=root/("v2tidemark"+arm+str(i))
    folder.mkdir(exist_ok=True)
    cfg=config(arm,i,proof,key)
    if (folder/"settings.json").exists():
        assert cfg==json.loads((folder/"settings.json").read_bytes())
    else:
        store(folder/"settings.json",cfg)
    for name,rows in saved.items():
        doc=folder/(name+".json")
        if doc.exists():
            continue
        elapsed={route:0. for route in cfg["routes"]}
        result={route:[None]*len(rows) for route in cfg["routes"]}
        before=[]
        restart=0
        old=0
        t=time.monotonic()
        for block in batches(name,rows):
            codes=[prefix(reader.codec,rows[j]) for j in block]
            _,state=reader.advance(codes)
            copy=replay(state)
            before.append(stamp(state))
            assert stamp(copy)==before[-1] and state_distance(copy,state)==0
            plan=None
            for route in cfg["routes"]:
                rec,cost,new,dt=speak(reader.net,port.mask,state,route,plan)
                elapsed[route]+=dt
                if route in ("adaptive","native"):
                    again,bill,end,_=speak(reader.net,port.mask,copy,route)
                    assert rec==again and torch.equal(bill,cost) and state_distance(new,end)==0
                    plan=cost
                    restart+=N
                if route=="one":
                    # Compare every piece with the unmodified RIVET evaluation path.
                    again,_,end,_=speak(reader.net,port.mask,copy,"native")
                    for x,y in zip(rec,again,strict=True):
                        assert all(x[k]==y[k] for k in ("ids","confidence","raw"))
                    assert state_distance(new,end)==0
                    old+=N
                for k,r in zip(block,rec,strict=True):
                    result[route][k]=r
            assert stamp(state)==before[-1]
        assert all(all(v is not None for v in a) for a in result.values())
        data=json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        p=folder/(name+".private")
        if p.exists():
            assert p.read_bytes()==data
        else:
            with p.open("xb") as out:
                out.write(data)
        store(doc,dict(config=signature(cfg),n=len(rows),source=sha256(data).hexdigest(),
              seconds=time.monotonic()-t,meter=elapsed,roundtrip=restart,baseline=old,
              states=signature(before)))
        print(arm,i,name,len(rows),round(time.monotonic()-t,2),restart,old,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    measure(a.root,a.arm,a.seed)
