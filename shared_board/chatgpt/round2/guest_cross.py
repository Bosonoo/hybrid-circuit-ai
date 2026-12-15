"""AX. The same facts, with changes in each of three parts of the wording."""
from pathlib import Path
import argparse
import sys
import hashlib
import json
import itertools
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json,load_json,words
from guest_book import PRACTICE,held,sentence
from guest_panels import N,RESERVED,build,forms_used
from guest_test import TICKS,collect
from guest_model import restore,Guests
from guest_bound import ORDER
from project import Spoken
from assemble import digest
from train import clock

SALT = 175219
CELLS = tuple("".join(x) for x in itertools.product("01",repeat=3))


def cross(seed,salt=SALT,reserved=RESERVED):
    assert forms_used(reserved).isdisjoint(forms_used(PRACTICE))
    rows,_ = build(seed,"W",salt,reserved)
    rng = np.random.default_rng([salt,seed,5])
    out = {k:[] for k in CELLS}
    for row in rows:
        i = row["changed"]
        names = row["who"]
        final = row["values"]
        assert all(held(n) for n in names+final+[row["stale"]])
        old = final.copy()
        old[i] = row["stale"]
        pick = lambda k:PRACTICE[k][rng.integers(len(PRACTICE[k]))]
        a = [sentence(pick(0),w,v) for w,v in zip(names[:4],old,strict=True)]
        change = sentence(pick(1),names[i],final[i])
        q = pick(2)
        asks = [sentence(q,w) for w in names]
        for k in CELLS:
            intro = a if k[0]=="0" else row["history"][:4]
            fix = change if k[1]=="0" else row["history"][-1]
            qs = asks if k[2]=="0" else row["queries"]
            alt = dict(row,history=intro+[fix],queries=qs)
            assert all(w in words(text) and v in words(text)
                       for w,v,text in zip(names[:4],old,intro,strict=True))
            assert final[i] in words(fix) and names[i] in words(fix)
            assert all(w in words(m) for w,m in zip(names,qs,strict=True))
            assert all(len(words(q))<=16 for q in alt["history"]+alt["queries"])
            out[k].append(alt)
    assert out["111"]==rows
    for k in CELLS:
        for j in range(3):
            twin = k[:j]+str(1-int(k[j]))+k[j+1:]
            for p,q in zip(out[k],out[twin],strict=True):
                assert (p["history"][:4]!=q["history"][:4])==(j==0)
                assert (p["history"][-1]!=q["history"][-1])==(j==1)
                assert (p["queries"]!=q["queries"])==(j==2)
    return out


def stamp(rows):
    b = json.dumps(rows,sort_keys=True,separators=(",",":")).encode()
    return hashlib.blake2b(b,digest_size=12).hexdigest()


@torch.inference_mode()
def score(name,c,tag="A1",load=restore,view=Guests):
    net,m = load(name,c,"cpu",tag)
    assert not m["blocked"] and m["name"]==name and m["model_hash"]==digest(net.state_dict())
    agent = view(net,c)
    info = dict(meta=m,ticks=TICKS,start=clock(),cells={})
    for k,rows in cross(int(name[1])).items():
        for row in rows:
            assert all(t.lower() not in c.inp and t not in c.out
                       for t in row["who"]+row["values"]+[row["stale"]])
        r,example = collect(agent,rows,"W",False)
        info["cells"][k] = dict(result=r,example=example,inputs=stamp(rows))
        print(name,k,clock(),"recorded",flush=True)
    info["end"] = clock()
    save_json(WORK/f"AX_{tag}_{name}_result.json",info)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=["check"]+list(ORDER))
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.names==["check"]:
        for seed in (1,2,3):
            d = cross(seed)
            print(seed,len(d),[stamp(d[k]) for k in ("000","111")])
    else:
        c = Spoken(load_json(WORK/"practice.json"))
        for n in a.names:
            score(n,c)
