"""Record initial values without serializing code, and reproduce an exact draw."""
from pathlib import Path
import sys
import argparse
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from cascade_fit import ORDER,digest
from cascade_model import make


def design(tag):
    if tag=="CA1":
        return ORDER,make
    assert tag=="CW1"
    from word_voltage import NAMES,make as word
    return NAMES,word


def bundle(tag):
    return WORK/f"{tag}_init.npz"


def restore(net,n,src,expect):
    with np.load(src,allow_pickle=False) as arrays:
        t = {k:torch.from_numpy(arrays[n+"/"+k]) for k in net.state_dict()}
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in t.values())
    net.load_state_dict(t,strict=True)
    assert digest(net.state_dict())==expect
    return net


def uniform(net,name,meta):
    # The optional input supplies the actual initial tensors in the fit
    # environment. No alternative hash or tolerance is accepted.
    src = os.environ.get("PULSE_INITIAL")
    if src:
        restore(net,name,Path(src),meta["model_parent"])
    assert digest(net.state_dict())==meta["model_parent"]


def create(tag):
    names,factory = design(tag)
    tensors = {}
    hashes = {}
    for n in names:
        net = factory(n[0],int(n[1]))
        t = net.state_dict()
        tensors.update({n+"/"+k:v.numpy() for k,v in t.items()})
        hashes[n] = digest(t)
    path = bundle(tag)
    WORK.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        np.savez(f,**tensors)
    for n in names:
        restore(factory(n[0],int(n[1])),n,path,hashes[n])
    save_json(WORK/f"{tag}_hashes.json",hashes)
    print(tag,len(names),"initialized and reloaded")


def compare(tag,left,right):
    names,factory = design(tag)
    a = load_json(left/f"{tag}_hashes.json")
    b = load_json(right/f"{tag}_hashes.json")
    assert set(a)==set(b)==set(names)
    stats = {}
    for n in names:
        def read(root,h):
            net = factory(n[0],int(n[1]))
            z = restore(net,n,root/f"{tag}_init.npz",h[n]).state_dict()
            return torch.cat([v.flatten() for v in z.values()])
        x = read(left,a)
        y = read(right,b)
        d = (x.double()-y.double()).abs()
        stats[n] = dict(first=a[n],second=b[n],count=len(x),changed=int((d!=0).sum()),
                        bits=int((x.view(torch.int32)!=y.view(torch.int32)).sum()),
                        maximum=float(d.max()),mean=float(d.mean()))
    return stats


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=("CA1","CW1"))
    create(p.parse_args().tag)
