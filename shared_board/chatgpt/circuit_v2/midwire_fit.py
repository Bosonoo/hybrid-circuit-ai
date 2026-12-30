"""MIDWIRE. Prospective timed intervention study, training only.

No examples or endpoints from the diagnostic are used to train the networks.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairwire_refit as previous
from pairwire_refit import original, lib, seal, START

PLANS = tuple((i, arm) for i in range(101,113) for arm in ("slots","tied"))


def root(work):
    d=previous.folder(work)
    for i,a in previous.ARMS:
        # Require original network digests and the 30 refit receipts.
        previous.trained(d,i,a)
        p=d/f"{i}_{a}.json"
        assert p.resolve()==p
        state=json.loads(p.read_bytes())
        assert (state["seed"],state["arm"])==(i,a)
        assert [q[0] for q in state["panels"]]==list(previous.LENGTHS)
        for n,t,y in state["panels"]:
            r=previous.reference("receipts",i,a,n)
            assert (t,y)==(r["tape"],r["choices"])
    new=d.parent/"v2midwire30"
    assert new.resolve()==new
    previous.guard(new)
    new.mkdir(exist_ok=True)
    return new


def target(d,i,a,suffix):
    assert (i,a) in PLANS
    p=d/f"{i}_{a}.{suffix}"
    assert p.resolve()==p
    return p


def train(d,i,a):
    net=original.initial(None,a,i)
    start=lib.digest(net)
    assert start not in {previous.reference("fits",k,a)["first"] for k in (1,2,3)}
    opt=torch.optim.Adam(net.parameters(),lr=.01,foreach=False)
    log=[]
    stop=io.BytesIO()
    for j in range(1,513):
        log.append(original.step(net,opt,i,j,"linked"))
        if j==100:
            with torch.no_grad():
                trial=original.deck.practice(i,81479)[0]
                state=net.flow(trial[:23])[1][-1].clone()
                after=trial[23:].clone()
                check=seal(*net.flow(after,state))
            torch.save(dict(after=after,carry=state,**lib.state(net,opt)),stop)
        if j%64==0:
            previous.guard(d)
    stop.seek(0)
    saved=torch.load(stop,weights_only=True,map_location="cpu")
    tmp=original.initial(None,a,i)
    optimizer=torch.optim.Adam(tmp.parameters(),lr=.01,foreach=False)
    lib.install(tmp,optimizer,saved)
    with torch.no_grad():
        assert seal(*tmp.flow(saved["after"],saved["carry"]))==check
    for j in range(101,111):
        assert original.step(tmp,optimizer,i,j,"linked")==log[j-1]
    assert lib.digest(net)==log[-1]["end"]
    trace=seal(json.dumps(log,sort_keys=True,allow_nan=False).encode("ascii"))
    fit=dict(seed=i,arm=a,total=net.n,initial=start,final=lib.digest(net),
             steps=len(log),repeated=10,course=previous.pack(v["new"] for v in log),
             saves=previous.pack(v["end"] for v in log),continued=check,trace=trace)
    return net,dict(fit=fit,log=log)


def receipt(d,i,a):
    q=json.loads(target(d,i,a,"json").read_bytes())
    assert (q["fit"]["seed"],q["fit"]["arm"])==(i,a)
    assert q["fit"]["trace"]==seal(json.dumps(q["log"],sort_keys=True,
                                      allow_nan=False).encode("ascii"))
    return q


def read(d,i,a):
    rec=receipt(d,i,a)
    m=original.initial(None,a,i)
    path=target(d,i,a,"pt")
    assert path.stat().st_size<1_000_000
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    assert lib.digest(m)==rec["fit"]["final"]==rec["log"][-1]["end"]
    return m.eval()


def refit(d, reverse):
    common={}
    for i,a in (PLANS[::-1] if reverse else PLANS):
        previous.guard(d)
        status=target(d,i,a,"again.json" if reverse else "json")
        original_path=target(d,i,a,"pt")
        if status.exists():
            assert json.loads(status.read_bytes())==receipt(d,i,a)
            model=read(d,i,a)
            info=receipt(d,i,a)
        else:
            model,info=train(d,i,a)
            if reverse:
                assert receipt(d,i,a)==info
            if not original_path.exists():
                assert not reverse
                with original_path.open("xb") as out:
                    torch.save(model.state_dict(),out)
            with status.open("x",encoding="ascii",newline="\n") as out:
                json.dump(info,out,allow_nan=False,sort_keys=True,separators=(",",":"))
        assert lib.digest(read(d,i,a))==lib.digest(model)
        q=info["fit"]
        assert common.setdefault(i,q["course"])==q["course"]
        print(i,a,q["trace"],round(time.monotonic()-START,3),flush=True)
    previous.guard(d)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    previous.setup()
    refit(root(args.work),args.reverse)
