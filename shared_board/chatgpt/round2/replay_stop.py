"""Reconstruct the stopped PWN measurement. This is not the lost temporary file.

The public check uses the stored figures. --local repeats the single-precision
operation, stopping at the original assertion and comparing every complete file.
No files are changed. Exact local matches can depend on hardware and libraries.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pulse_names import (Codec,FACTORY,STEPS,COUNT,ALL,REPEAT,State,ORDER,
                         cases,setup,checked,pack,answer,gap,repair)
from receipts import stop_case,stopped

SAVED = HERE/"checks"/"receipts"/"stopped"
RUNS = tuple(k+s for s in "123" for k in "CFGP")
CHECKS = ("P","C","R")


class OffTolerance(Exception):
    pass


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def public():
    stop_case()
    for name in RUNS[:7]:
        f = SAVED/f"PWN_PW1_{name}_result.json"
        stopped(read(f),f)
    for name in RUNS:
        f = HERE/"results"/"PWN"/f"PWN_PW1_{name}_precise.json"
        a = read(f)
        for side in ORDER:
            for k,t in zip(CHECKS,a["single"][side]["shift"],strict=True):
                if t["above"]:
                    return name,side,k,t["above"],t["elements"]
    raise AssertionError("Recorded failure absent")


@torch.inference_mode()
def run_until_stop(net,c,q,device):
    p = net.physical()
    assert net.clock.dtype==torch.float32
    batches = defaultdict(list)
    norms = {k:[[],[]] for k in ALL}
    step = 24
    for i in range(0,COUNT,step):
        past = q["front"][i:i+step].to(device)
        _,s = net.listen(past,params=p)
        s = State(*(z.repeat_interleave(2,0) for z in s))
        selected = slice(2*i,2*(i+step))
        state = {}
        for key,row in q["turns"].items():
            _,v = net.listen(row[selected].to(device),s,p)
            state[key] = v
            for t,x in enumerate(v):
                assert x.isfinite().all()
                norms[key][t].extend(gap(x))
        for k,j in REPEAT.items():
            for suffix,v in repair(state[k],state[j]).items():
                state[k+suffix] = v
        for k,v in state.items():
            memory = State(*(t.repeat_interleave(4,0) for t in v))
            x = q["asks"].to(device).repeat(2*step,1).unsqueeze(1)
            y = net(x,memory,p)[0][:,0]
            assert y.isfinite().all()
            if i==0 and k in ("P","C","R"):
                prefix = torch.cat([past.repeat_interleave(2,0),q["turns"][k][selected].to(device)],1)
                direct = net(torch.cat([prefix,x[::4]],1),params=p)[0][:,-1]
                lhs = y[::4]
                diff = (lhs-direct).abs()
                try:
                    torch.testing.assert_close(lhs,direct,atol=.0005,rtol=.003)
                except AssertionError:
                    bad = int((diff>.0005+.003*direct.abs()).sum())
                    assert bad>0
                    raise OffTolerance(k,bad,diff.numel()) from None
            batches[k].extend(answer(c,x) for x in y.argmax(-1).tolist())
    for k,j in REPEAT.items():
        assert all(a==batches[j][i^4] for i,a in enumerate(batches[k+"other"]))
        if not net.live:
            assert batches[k+"wire"]==batches[k+"other"] and batches[k+"node"]==batches[k+"recover"]
    return dict(inputs=q["inputs"],norms=norms,replies={k:pack(v) for k,v in batches.items()})


def local(expected):
    setup()
    c = Codec()
    for index,name in enumerate(RUNS):
        net,_,m = checked(name,c,"cuda","PW1",FACTORY["PW1"],STEPS)
        tests = {}
        for side in ORDER:
            try:
                tests[side] = run_until_stop(net,c,cases(c,int(name[1]),side),"cuda")
            except OffTolerance as exc:
                observed = (name,side,*exc.args)
                assert index==7 and expected==observed,observed
                print("Local first failure",*observed)
                return
        assert index<7
        f = SAVED/f"PWN_PW1_{name}_result.json"
        result = json.loads(json.dumps(dict(meta=m,cases=tests),allow_nan=False))
        assert result==read(f),name
        print("Local match",name,flush=True)
    raise AssertionError("Local failure absent")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local",action="store_true")
    args = ap.parse_args()
    assert __debug__
    first = public()
    print("Public first failure",*first,flush=True)
    if args.local:
        local(first)
