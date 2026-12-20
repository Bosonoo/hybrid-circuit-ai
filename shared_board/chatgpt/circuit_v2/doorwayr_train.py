"""DOORWAYR. Same printer and two heads, 768 revised practice lines."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from doorway_train import (BATCH,STEPS,N,WIDTH,settings as original,fit,digest,digest_array,assembly,features,
                            KINDS,FAMILIES,scene,Menu,line,codes,deck,last_voltage,raw_weights,store,signature)
from doorwayr_cases import practice,audit

COURSE="f5f99334b1c2d205990fe4864126e9f9603c94224d6ff8feaf8f38d4993f3df3"
BLIND="ac301aed68fc06b7f22fef5029f63a6b77af315d6f37cf5302d12ddc138aa2d4"


def settings(family,seed,proof):
    cfg=original(family,seed,proof)
    a=audit()
    assert a["course"]==COURSE and a["blind"]==BLIND and a["original"]==cfg["cases"]
    for m in ("doorwayr_cases","doorwayr_train"):
        cfg["source"][m]=digest(Path(__file__).with_name(m+".py"))
    return dict(cfg,new=a)


def exposure(actor):
    # Count replaced and retained training signals, including the four boundaries.
    def size(rows):
        return sum(4+len(actor.port.encode(codes(d["prompt"]))) for d in rows)
    return [size(deck(False)),size(practice())]


@torch.inference_mode()
def gather(actor,bank):
    examples=list(practice())
    assert len(examples)==N
    # Both readouts consume the very same sensory exposure.
    accum=[]
    for i in range(0,N,BATCH):
        signals=[]
        for d in examples[i:i+BATCH]:
            world=Menu(bank,scene(d["group"]),d["prompt"])
            ink=line(actor.w,world.frame(),68)
            assert ink is not None and np.array_equal(ink,codes(d["prompt"]))
            signals.append(torch.tensor([0,1,*actor.port.encode(ink),3]))
        x=torch.nn.utils.rnn.pad_sequence(signals,batch_first=True,padding_value=4)
        v,_=last_voltage(actor.net,x,actor.net.initial(len(x)))
        cue=torch.stack([features(x,v,actor.net,k) for k in KINDS])
        assert cue.shape==(2,len(x),WIDTH) and torch.isfinite(cue).all()
        accum.append(cue)
    return torch.cat(accum,1),torch.tensor([e["intent"] for e in examples])


def run(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=assembly(root,family,seed,"live",torch.zeros((3,WIDTH+1)))
    cfg=settings(family,seed,proof)
    dest=root/("v2doorwayrfit"+family+str(seed))
    dest.mkdir(exist_ok=True)
    p=dest/"settings.json"
    if p.exists():
        assert cfg==json.loads(p.read_bytes())
    else:
        store(p,cfg)
    assert not (dest/"result.json").exists()
    t0=time.monotonic()
    x,y=gather(actor,bank)
    before=time.monotonic()-t0
    w,metrics,counts=fit(x.clone(),y.clone())
    elapsed=time.monotonic()-t0
    again,numbers,reads=fit(x.clone(),y.clone())
    assert torch.equal(w,again) and metrics==numbers and reads==counts
    assert raw_weights(actor.net)==proof["language"]["sha256"]
    f=dest/"readout.npy"
    if f.exists():
        assert np.array_equal(w.numpy(),np.load(f,allow_pickle=False))
    else:
        with f.open("xb") as stream:
            np.save(stream,w.numpy(),allow_pickle=False)
    res=dict(settings=signature(cfg),signal=digest_array(x),target=digest_array(y),steps=metrics,
             correct=counts,contacts=exposure(actor),cpu=elapsed,seen=before,repeat=True,file=digest(f))
    store(dest/"result.json",res)
    print(family,seed,counts,round(before,2),round(elapsed,2),res["file"],flush=True)


def restore(root,family,seed,kind):
    path=root/("v2doorwayrfit"+family+str(seed))
    cfg=json.loads((path/"settings.json").read_bytes())
    doc=json.loads((path/"result.json").read_bytes())
    f=path/"readout.npy"
    assert doc["settings"]==signature(cfg) and doc["repeat"] and doc["file"]==digest(f)
    w=torch.from_numpy(np.load(f,allow_pickle=False))
    assert w.shape==(len(KINDS),3,WIDTH+1)
    actor,bank,info=assembly(root,family,seed,kind,w[KINDS.index(kind)])
    assert cfg==settings(family,seed,info)
    return actor,bank,dict(settings=signature(cfg),file=doc["file"],kind=kind,weights=digest_array(actor.contact))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",choices=(1,2,3),type=int)
    args=cli.parse_args()
    run(args.root,args.family,args.seed)
