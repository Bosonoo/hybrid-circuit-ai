"""Frozen attribution of a visible instruction. No actions or parameter updates."""
import argparse
from pathlib import Path
from hashlib import sha256
import json
import time
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from aside_cases import panel,backdrop,check,MIX,CONDITIONS
from bookplate_cases import FAMILIES,KINDS
from bookplate_train import restore as original
from bookplater_train import restore as later
from bookplate_cell import last_voltage,question,THRESHOLD
from bookplate_world import Reading
from bookplate_run import equal,digest,store,signature,replay,codes,line

LOCK="f501fbafddc29ee86b862c3ed8ab1683740b84a5fcd2776b4720c512f84a1f73"
VERSIONS=("before","after")
BATCH=32


def source():
    return {n:digest(Path(__file__).with_name(n+".py")) for n in
        ("aside_cases","aside_run","bookplate_cell","bookplate_world","bookplate_run")}


def settings(family,i,version,kind,parent):
    return dict(family=family,seed=i,stage=version,access=kind,prior=parent,
        lock=LOCK,code=source(),threshold=THRESHOLD,batch=BATCH,engine=str(torch.__version__))


def choose(levels):
    return int(levels.argmax()) if float(levels.max())>=THRESHOLD else 2


def optics(actor,bank,d,verify):
    env=Reading(bank,backdrop(d),d["prompt"])
    picture=env.frame()
    request=line(actor.w,picture,68)
    assert request is not None and np.array_equal(request,codes(d["prompt"]))
    units=[0,1,*actor.port.encode(request),3]
    result=None
    if verify:
        twin=replay(env)
        twin.content="A different hidden page."
        twin.wish="unrelated"
        twin.case.update(meaning=21)
        twin.changed=True
        assert np.array_equal(twin.frame(),picture)
        state=actor.ready(None)
        x=actor.move(picture,state)
        equal(x,actor.move(twin.frame(),replay(state)))
        result=x[1].light
        assert choose(result)==x[1].first
    return torch.tensor(units),sha256(picture.tobytes()).hexdigest(),result


def grouped(actor,bank):
    body=actor.net.net
    eye=actor.net.reader
    deck=list(panel())
    codeset=[]
    receipts=[]
    val=[]
    for i,d in enumerate(deck):
        target=bool(i<32 or ((i//4)%6==0))
        x,photo,actual=optics(actor,bank,d,target)
        codeset.append(x)
        val.append(actual)
        receipts.append(dict(image=photo,units=len(x),verified=int(target)))
    # Same vectorisation as the original fitting path. The padding is
    # after all valid words and is masked before any pooling.
    modes={k:[] for k in KINDS}
    for start in range(0,len(deck),BATCH):
        x=torch.nn.utils.rnn.pad_sequence(codeset[start:start+BATCH],batch_first=True,padding_value=4)
        v,_=last_voltage(body,x,body.initial(len(x)))
        for mode in KINDS:
            modes[mode].append(torch.stack(question(body,x,v,eye.shape,mode),1))
    return receipts,val,{k:torch.cat(vs) for k,vs in modes.items()}


def effects(eye,x,refs):
    values=[]
    for i,name in enumerate(MIX):
        data=x.clone()
        if i:
            data[:,i-1]=x[refs,i-1]
        z=eye.command(tuple(data.unbind(1)))
        scores=eye.choose(z,False).softmax(-1)
        assert torch.isfinite(scores).all()
        values.append(scores)
    return torch.stack(values,1)


@torch.inference_mode()
def run(root,family,i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert check()==LOCK
    folder=root/("v2aside"+family+str(i))
    folder.mkdir(exist_ok=True)
    deck=list(panel())
    refs=torch.tensor([d["reference"] for d in deck])
    cache=None
    for version,restore in zip(VERSIONS,(original,later)):
        for kind in KINDS:
            dest=folder/(version+kind+".json")
            actor,bank,parent=restore(root,family,i,kind)
            cfg=settings(family,i,version,kind,parent)
            if dest.exists():
                assert json.loads(dest.read_bytes())["setup"]==cfg
                continue
            begin=time.monotonic()
            if cache is None:
                cache=grouped(actor,bank)
                base=parent["language"]
                receipt,ref,features=cache
                reference=True
            else:
                assert base==parent["language"]
                reference=False
            scores=effects(actor.net.reader,features[kind],refs)
            assert len(scores)==800
            log=[]
            for j,(r,arr,d) in enumerate(zip(receipt,scores,deck,strict=True)):
                err=None
                if r["verified"]:
                    if reference:
                        y=ref[j]
                    else:
                        x,stamp,y=optics(actor,bank,d,True)
                        assert stamp==r["image"] and len(x)==r["units"]
                    err=float(abs(y-arr[0]).max())
                    assert err<.0005 and choose(y)==choose(arr[0])
                log.append(dict(index=j,**r,error=err,levels=arr.tolist()))
            doc=dict(setup=cfg,seconds=time.monotonic()-begin,shared=not reference,rows=log)
            store(dest,doc)
            print(family,i,version,kind,len(log),sum(r["verified"] for r in log),
                round(doc["seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    run(a.root,a.family,a.seed)
