"""Fit on identical menu practice. Only the base language course varies."""
from pathlib import Path
import sys
import argparse
import time
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import doorway_train as menu
import orchard_load as other
from quarto_cases import lock,COURSES
from quarto_audit import LOCK,COURSES as READING,read,stamp
from doorway_cases import FAMILIES,KINDS
from book_train import signature,digest,store


def audit(root,i):
    assert lock()==LOCK
    res={}
    for k in READING:
        f=root/"v2quartoaudit"/(k+str(i)+".json")
        t=json.loads(f.read_bytes())
        _,raw=read(root,i,k)
        assert t["setup"]==stamp(root,i,k,raw)
        assert t["names"]==t["phrases"]==0
        res[k]=digest(f)
    return res


def source():
    return {**menu.source(),**{k:digest(Path(__file__).with_name(k+".py")) for k in
          ("orchard_load","quarto_train","quarto_cases","quarto_audit")}}


def make(root,family,i,course,kind,w):
    assert course in COURSES
    tag=family+str(i)
    reader,port,proof=(menu.prepared(root,tag,"bare") if course=="spindle"
                       else other.prepared(root,tag,"bare","plain"))
    assert menu.raw_weights(reader.net)==proof["sha256"]
    typ="gru" if family=="equalres" else "rc"
    actor=menu.Front(root,i,typ,reader.net,port,w,kind)
    bank,stamp0=menu.atlas(root)
    return (reader,port),actor,bank,dict(language=proof,optics=actor.proof,font=stamp0)


def settings(root,family,i,proof):
    config=menu.settings(family,i,proof)
    config.update(source=source(),study=LOCK,audit=audit(root,i),course="orchard")
    return config


def fit(root,family,i):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    _,actor,bank,proof=make(root,family,i,"orchard","live",torch.zeros(3,menu.WIDTH+1))
    cfg=settings(root,family,i,proof)
    folder=root/("v2quartofit"+family+str(i))
    folder.mkdir(exist_ok=True)
    f=folder/"settings.json"
    if not f.exists():
        store(f,cfg)
    assert json.loads(f.read_bytes())==cfg
    result=folder/"result.json"
    if result.exists():
        restore(root,family,i,"orchard","live")
        return
    start=time.monotonic()
    x,y=menu.gather(actor,bank)
    seen=time.monotonic()-start
    w,steps,counts=menu.fit(x.clone(),y.clone())
    elapsed=time.monotonic()-start
    twin,nums,tcounts=menu.fit(x.clone(),y.clone())
    assert torch.equal(w,twin) and steps==nums and counts==tcounts
    assert menu.raw_weights(actor.net)==proof["language"]["sha256"]
    p=folder/"readout.npy"
    if p.exists():
        assert np.array_equal(w.numpy(),np.load(p,allow_pickle=False))
    else:
        with p.open("xb") as stream:
            np.save(stream,w.numpy(),allow_pickle=False)
    t=dict(settings=signature(cfg),signal=menu.digest_array(x),target=menu.digest_array(y),
          steps=steps,correct=counts,cpu=elapsed,seen=seen,repeat=True,file=digest(p))
    old=root/("v2doorwayfit"+family+str(i))
    otherfit=json.loads((old/"result.json").read_bytes())
    assert t["target"]==otherfit["target"]
    store(result,t)
    print(family,i,counts,round(elapsed,2),t["file"],flush=True)


def restore(root,family,i,course,kind):
    stem="v2doorwayfit" if course=="spindle" else "v2quartofit"
    folder=root/(stem+family+str(i))
    cfg=json.loads((folder/"settings.json").read_bytes())
    doc=json.loads((folder/"result.json").read_bytes())
    p=folder/"readout.npy"
    assert doc["settings"]==signature(cfg) and doc["file"]==digest(p) and doc["repeat"]
    w=torch.from_numpy(np.load(p,allow_pickle=False))
    assert w.shape==(len(KINDS),3,menu.WIDTH+1)
    pair,actor,bank,info=make(root,family,i,course,kind,w[KINDS.index(kind)])
    assert cfg==(menu.settings(family,i,info) if course=="spindle" else settings(root,family,i,info))
    return pair,actor,bank,dict(settings=signature(cfg),file=doc["file"],kind=kind,
                              weights=menu.digest_array(actor.contact))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    fit(a.root,a.family,a.seed)
