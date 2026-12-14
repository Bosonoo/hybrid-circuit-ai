"""HCR. Remove the value direction in the same write. Never inspect a name at inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

from lessons import HERE,WORK,words,load_json,save_json
from meaning_test import (PANELS,SALT,prepare,run,digest,advance,update,Links,offline,load,
                          Linked,Spoken,setup,clock,N,B,QUIET,MOTION)
from meaning import FLOOR

FRESH = 7639281
CONDITIONS = ("normal","change","project","both")


def reject(k,v):
    x = k-(k*v).sum(-1,keepdim=True)*v
    return x/x.norm(dim=-1,keepdim=True).clamp_min(.25)


def key(batch):
    rows,want,view,_,_ = batch
    h = hashlib.sha256(json.dumps(rows).encode())
    for x in (want,*view):
        h.update(x.tobytes())
    return h.hexdigest()


def inventory(d,c):
    def names(t):
        return {w.lower() for row in t[0] for s in row for w in words(s)
                if len(w)==8 and w[0].isupper() and w.lower() not in c.inp}
    old = {(i,k):prepare(k,i,d,c) for i in (1,2,3) for k in PANELS}
    used = set()
    for (i,k),data in old.items():
        want = names(data)
        assert len(want)==N*3*PANELS[k]
        used.update(want)
        for arm in "CG":
            path = HERE/"results"/"HC"/f"HC_{arm}{i}_result.json"
            assert key(data)==load_json(path)[k]["inputs"]
    # Include old HC words in the name exclusion list. This changes only
    # the test generator. The loaded vocabulary and weights stay intact.
    fresh = {}
    for i in (1,2,3):
        for kind,depth in PANELS.items():
            if kind=="U":
                blocked = tblock
            else:
                blocked = dict(d,novel=list(d["novel"])+sorted(used))
            if kind=="T":
                tblock = blocked
            batch = prepare(kind,i,blocked,c,FRESH)
            want = names(batch)
            assert len(want)==N*3*depth
            if kind=="U":
                base = fresh[i,"T"]
                assert want==names(base)
                assert all(x[:-2]==y[:-2] for x,y in zip(batch[0],base[0]))
                assert all(np.array_equal(x,y) for x,y in zip(batch[2],base[2]))
                assert np.all((batch[1]!=base[1]) & (batch[1]!=np.roll(base[1],N)))
            else:
                assert not used.intersection(want)
                used.update(want)
            fresh[i,kind] = batch
            assert key(batch)!=key(old[i,kind])
    return old,fresh


def artificial(panels,device):
    for batches in panels:
        for i in (1,2,3):
            print(i,hashlib.sha256("".join(key(batches[i,k]) for k in PANELS).encode()).hexdigest()[:24])
    u = torch.eye(4,device=device).expand(B,4,4)
    x,y,z,w = u.unbind(1)
    same = torch.zeros_like(x)
    assert torch.equal(reject(x,x),same)
    assert torch.equal(reject(x,y),x)
    assert torch.equal(reject(x,same),x)
    k = (x+y)/np.sqrt(2.)
    torch.testing.assert_close(reject(k,y),x)
    data = [(k,y,x[:,:1]),((x+z)/np.sqrt(2.),z,x[:,:1]),(y,w,x[:,:1])]
    for floor in (0.,FLOOR):
        base = Links(u,torch.zeros_like(u))
        live = base
        for a,b,g in data:
            live = update(reject(a,b),b,g,live,floor)
        r = offline(data,base,live,None,floor,reject)
        assert max(t["max"] for t in r["reconstruction"].values())<1e-5
        assert bool(floor)==(r["reverse"]["M"]["max"]>.1)
    print("Disjoint fresh names and views, synthetic orthogonal, repeated and null tests passed.")


@torch.inference_mode()
def evaluate(name,c,panels,device):
    net,meta = load(name,c,device,"H1R")
    agent = Linked(net,c)
    row = dict(name=name,meta=meta,model_hash=digest(net.state_dict()),started=clock(),
               salts=[SALT,FRESH],floor=FLOOR,quiet=QUIET,motion=MOTION)
    examples = {}
    for index,batches in enumerate(panels):
        tag = ("first","fresh")[index]
        row[tag],examples[tag] = {},{}
        for kind in PANELS:
            batch = batches[int(name[1]),kind]
            current = dict(panel=key(batch),length=len(batch[0][0]))
            sample = {}
            for mode in CONDITIONS[0 if index else 2:]:
                rule = "normal" if mode in ("normal","project") else "change"
                transform = reject if mode in ("project","both") else None
                current[mode],sample[mode] = run(agent,kind,batch,rule,transform,mode=="both")
                assert agent.net.budget==12
            row[tag][kind],examples[tag][kind] = current,sample
            print(clock(),"HCR",name,tag,kind,"recorded",flush=True)
    assert row["model_hash"]==digest(net.state_dict())
    row["ended"] = clock()
    save_json(WORK/f"HCR_{name}_examples.json",examples,compact=True)
    save_json(WORK/f"HCR_{name}_result.json",row)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    panels = inventory(d,c)
    if a.names==["check"]:
        artificial(panels,a.device)
    else:
        for name in a.names:
            evaluate(name,c,panels,a.device)
