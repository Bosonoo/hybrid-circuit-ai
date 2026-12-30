"""WEIGHWIRE. Thirty-six new paired starts with exact independent refits.

This module has no evaluation code. The same practice routine is imported
without changes from the earlier twenty-four-start registration.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import midwire_fit as first
from midwire_fit import previous, START, original, lib


PLANS=tuple((i,a)for i in range(201,237)for a in ("slots","tied"))


def root(work):
    # No other private checkpoints are needed. The training function
    # keeps its original comparison with the archived initial digests.
    p=previous.folder(work).parent/"v2weighwire30"
    assert p.resolve()==p and not p.is_symlink()
    previous.guard(p)
    p.mkdir(exist_ok=True)
    return p


def target(d,i,a,ext):
    assert (i,a) in PLANS and ext in ("json","again.json","pt")
    p=d/f"{i}_{a}.{ext}"
    assert p.resolve()==p and not p.is_symlink()
    return p


def receipt(d,i,a):
    f=json.loads(target(d,i,a,"json").read_bytes())
    r=f["fit"]
    assert (r["seed"],r["arm"])==(i,a) and r["repeated"]==10
    assert r["steps"]==len(f["log"])==512
    assert r["trace"]==first.seal(json.dumps(f["log"],sort_keys=True,
                                 allow_nan=False).encode("ascii"))
    assert r["saves"]==previous.pack(row["end"] for row in f["log"])
    assert r["course"]==previous.pack(row["new"] for row in f["log"])
    assert r["final"]==f["log"][-1]["end"]
    return f


def read(d,i,a):
    r=receipt(d,i,a)["fit"]
    net=original.initial(None,a,i)
    assert lib.digest(net)==r["initial"] and r["total"]==net.n
    p=target(d,i,a,"pt")
    assert p.stat().st_size<1000000
    net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
    assert lib.digest(net)==r["final"]
    return net.eval()


def run(work,reverse):
    d=root(work)
    shared={}
    starts=set()
    for i,a in PLANS[::(-1 if reverse else 1)]:
        previous.guard(d)
        p=target(d,i,a,"pt")
        log=target(d,i,a,"again.json"if reverse else "json")
        if log.exists():
            f=receipt(d,i,a)
            assert json.loads(log.read_bytes())==f
        else:
            net,f=first.train(d,i,a)
            if reverse:
                assert receipt(d,i,a)==f
            if p.exists():
                state=original.initial(None,a,i)
                assert p.stat().st_size<1000000
                state.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
                assert lib.digest(state)==lib.digest(net)
            else:
                assert not reverse
                with p.open("xb")as out:torch.save(net.state_dict(),out)
            with log.open("x",encoding="ascii",newline="\n") as out:
                json.dump(f,out,allow_nan=False,sort_keys=True,separators=(",",":"))
        assert receipt(d,i,a)==f
        read(d,i,a)
        v=f["fit"]
        assert shared.setdefault(i,v["course"])==v["course"]
        assert v["initial"] not in starts
        starts.add(v["initial"])
        print(i,a,v["trace"],round(time.monotonic()-START,3),flush=True)
    assert len(set(shared.values()))==36 and len(starts)==72
    previous.guard(d)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    previous.setup()
    run(args.work,args.reverse)
