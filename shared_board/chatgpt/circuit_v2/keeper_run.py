"""Local continuation and interruption trials. Keep fitted currents and raw replies private."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from book_train import digest,store
from waymark_run import dump
from refrain_load import fitted
from spindle_load import prepared
from keeper_cases import ARMS, POLICIES, deck, stamp, RIDGE, CAP, SEED, verdict
from keeper_cell import fit,examine,gap,start
from refrain_cases import simple


def score(rows,paths):
    results={}
    keys=set(POLICIES)
    assert set(paths)==keys and len(rows)==192
    for key in POLICIES:
        marks=[]
        for ref,value in zip(rows,paths[key],strict=True):
            out=value["output"]
            ended=out["reason"]=="end"
            assert out["reason"] in ("end","limit") and 0<=out["blocked"]<=CAP
            assert len(out["ids"])+(1 if ended else 0)<=CAP
            assert value["first"] in (0,1) and value["second"] in (0,1)
            ok=int(ended and simple(out["text"])==simple(ref["expected"]))
            marks.append(ok)
        protected=sum(marks[128:])
        accepted=[d["first"] for d in paths[key]]
        update=[d["second"] for d in paths[key]]
        assert accepted[::2]==accepted[1::2]
        if key in ("continuous","first","oracle"):
            assert all(accepted)
            assert update==([int(key=="continuous")]*192 if key!="oracle" else [0,1]*96)
        pairs=[a*b for a,b in zip(marks[::2],marks[1::2],strict=True)]
        activated=sum(d["output"]["blocked"] for d in paths[key])
        results[key]=dict(n=len(marks),responses=sum(marks),held=sum(marks[:128:2]),new=sum(marks[1:128:2]),
             pairs=sum(pairs[:64]),protected=protected,names=sum(r["field"]=="name" and bool(t)
                   for r,t in zip(rows,marks,strict=True)),jobs=sum(r["field"]=="job" and bool(t)
                   for r,t in zip(rows,marks,strict=True)),both_protected=sum(pairs[64:]),
             long_pairs=sum(r["long"]*p for r,p in zip(rows[:128:2],pairs[:64],strict=True)),
             first_saved=sum(accepted[::2]),kept=96-sum(update[::2]),changed=sum(update[1::2]),
             intent_pairs=sum((1-a)*b for a,b in zip(update[::2],update[1::2],strict=True)),
             blocked=activated,ended=sum(d["output"]["reason"]=="end" for d in paths[key]))
    return results,verdict(results)


def sources():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("keeper_cases","keeper_cell","keeper_run","book_rivet","refrain_cell","refrain_cases",
             "refrain_load","spindle_load","ribbon_port","book_residual","book_cell")}


@torch.inference_mode()
def run(root,phase,arm,seed):
    tag=arm+str(seed)
    dest=root/("v2keeper"+phase+tag)
    reader,port,proof=(fitted if phase=="prior" else prepared)(root,tag[4:],arm[:4])
    baseline=start(reader.net,1)
    width=sum(t.numel() for layer in baseline for t in layer)
    cfg=dict(arm=arm,seed=seed,phase=phase,study=stamp(),proof=proof,code=sources(),
             control_seed=SEED,ridge=RIDGE,max_pieces=CAP,base_state=width,total_state=2*width+1,
             gate_weights=reader.net.d+1,training=384,test=96)
    dest.mkdir(exist_ok=True)
    data=dest/"result.json"
    if data.exists():
        assert cfg==json.loads(data.read_bytes())["settings"]
        return
    train=deck()
    test=deck(True)
    t0=time.monotonic()
    weights,learning,rewards=fit(reader,train)
    assert learning["contacts"]==cfg["gate_weights"]
    raw=weights.numpy().astype("<f4").tobytes()
    dump(dest/"terminals.f32",raw)
    check=rewards.numpy().astype("<f8").tobytes()
    dump(dest/"reward.f64",check)
    tf=time.monotonic()
    print("fit",phase,tag,round(tf-t0,2),learning["agreement"],flush=True)
    paths=examine(reader,port.mask,weights,test)
    metrics,decisions=score(test,paths)
    blob=json.dumps(paths,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    dump(dest/"paths.private",blob)
    report=dict(settings=cfg,learning=learning,score=metrics,decision=decisions,
                training_seconds=tf-t0,testing_seconds=time.monotonic()-tf,restored=True,
                responses=sha256(blob).hexdigest(),parameters=sha256(raw).hexdigest(),
                reward=sha256(check).hexdigest())
    store(data,report)
    print("checked",phase,tag,round(time.monotonic()-tf,2),
          [v["pairs"] for v in metrics.values()],[v["protected"] for v in metrics.values()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("prior","after"))
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    run(a.root,a.phase,a.arm,a.seed)
