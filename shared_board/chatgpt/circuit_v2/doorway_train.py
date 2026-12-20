"""Fit two linear readouts against visible requests. No change to the base cascade."""
import sys
from pathlib import Path
import time
import argparse
import json
import torch
from torch.nn import functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import store,digest,signature
from spindle_load import prepared
from keyway_world import atlas
from keyway_cell import line
from galley_run import codes
from quarters_train import raw_weights
from doorway_cases import FAMILIES,KINDS,scene,deck,lock
from doorway_world import Menu
from doorway_cell import WIDTH,THRESHOLD,Front,features,last_voltage

BATCH=24
N=1536
STEPS=320
RATE=.012
L2=.003
LOCK="bd8f05dbd5f3917687fa29488a9e0169882d2dca7f59181ed932a1a4c2d5e103"


def source():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in (
      "doorway_train","doorway_cases","doorway_cell","doorway_world","typecase_cell",
      "spindle_load","keyway_cell","keyway_world","daybook_cell","ribbon_port",
      "ribbon_cell","ribbon_world","galley_cell","porthole_cell","porthole_light")}


def assembly(root,family,seed,kind,contact):
    reader,port,proof=prepared(root,family+str(seed),"bare")
    assert raw_weights(reader.net)==proof["sha256"]
    typ="gru" if family=="equalres" else "rc"
    actor=Front(root,seed,typ,reader.net,port,contact,kind)
    bank,stamp=atlas(root)
    return actor,bank,dict(language=proof,optics=actor.proof,font=stamp)


def settings(family,seed,origin):
    assert LOCK==lock()
    return dict(family=family,seed=seed,identity=origin,source=source(),cases=LOCK,weight=L2,steps=STEPS,
       rate=RATE,optimizer="AdamW",clip=1.,batch=BATCH,total=N,threshold=THRESHOLD,device="cpu",
       directions=list(KINDS),width=WIDTH,live=(WIDTH+1)*3,engine=str(torch.__version__))


def digest_array(t):
    from hashlib import sha256
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def gather(actor,bank):
    examples=list(deck(False))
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


def fit(signal,target,steps=STEPS):
    """Equal initialisation, arithmetic, exposure and consecutive mini-batch order."""
    w=torch.zeros(2,3,WIDTH+1,requires_grad=True)
    opt=torch.optim.AdamW([w],lr=RATE,weight_decay=L2,foreach=False)
    inputs=F.pad(signal,(0,1),value=1.)
    n=target.numel()
    assert n%BATCH==0
    metrics=[]
    for i in range(steps):
        j=(i*BATCH)%n
        x=inputs[:,j:j+BATCH]
        y=target[j:j+BATCH]
        out=x@w.transpose(1,2)
        loss=torch.stack([F.cross_entropy(o,y) for o in out])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        g=w.grad.flatten(1).norm(dim=1)
        w.grad.div_(g[:,None,None].clamp_min(1.))
        opt.step()
        assert torch.isfinite(w).all()
        metrics.append(dict(step=i+1,loss=loss.detach().tolist(),gradient=g.detach().tolist(),
               correct=(out.argmax(-1)==y).sum(1).tolist()))
    with torch.no_grad():
        pred=(inputs@w.transpose(1,2)).softmax(-1)
        raw=pred.argmax(2)
        chosen=torch.where(pred.max(-1).values>=THRESHOLD,raw,2)
        counts=(chosen==target).sum(1).tolist()
    return w.detach(),metrics,counts


def run(root,family,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,bank,proof=assembly(root,family,seed,"live",torch.zeros((3,WIDTH+1)))
    cfg=settings(family,seed,proof)
    dest=root/("v2doorwayfit"+family+str(seed))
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
             correct=counts,cpu=elapsed,seen=before,repeat=True,file=digest(f))
    store(dest/"result.json",res)
    print(family,seed,counts,round(before,2),round(elapsed,2),res["file"],flush=True)


def restore(root,family,seed,kind):
    path=root/("v2doorwayfit"+family+str(seed))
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
