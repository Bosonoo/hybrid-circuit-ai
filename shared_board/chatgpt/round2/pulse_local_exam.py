"""PW1R. A third independent pair of readers and removal of local write control."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_world import NAMES,STEPS,TAG as OLD,make as prior,setup
from pulse_world_exam import Text,Codec,checked,read,effects,WORK,save_json,clock,exam
from world_exam import run,answer,digest,pack
import torch

TAG = "PW1R"
ADDED = {"short":8100,"long":8101}


def no_control(net,c,book,device):
    assert net.live
    x = book.inputs.to(device)
    i,j = book.at.to(device)
    core = net.pulsecore
    assert not core.flat
    try:
        core.flat = True
        seq,state = run(net,x)
        y = [answer(c,v) for v in seq[i,j].tolist()]
        return dict(answers=pack(y),counts=book.first_right(y),end=digest(state._asdict())[:32])
    finally:
        core.flat = False


def check_start(tag,n,m):
    if tag==OLD:
        return m["model_parent"][:32]
    from pulse_local import NEW
    data = torch.load(WORK/f"{tag}_{n}.pt",weights_only=True,map_location="cpu")
    start = data["initial"]
    assert digest(start)==m["model_parent"]
    shared = {k:v for k,v in start.items() if k!=NEW}
    if n[0] in "CP":
        assert tuple(start[NEW].shape)==(6,80) and not start[NEW].count_nonzero()
    else:
        assert NEW not in start
    earlier = torch.load(WORK/f"{OLD}_{n}.pt",weights_only=True,map_location="cpu")
    old = digest(earlier["initial"])
    assert old==earlier["meta"]["model_parent"]==digest(shared)
    return old[:32]


def extra(names,device,previous):
    c = Codec()
    if previous:
        tag,factory = OLD,prior
    else:
        from pulse_local import make
        tag,factory = TAG,make
    more = {k:Text(c,k,seed=j) for k,j in ADDED.items()}
    regular = {k:Text(c,k) for k in ("short","long","fresh","extended")} if not previous else {}
    for n in names:
        net,carry,m = checked(n,c,device,tag,factory,STEPS)
        samples = {k:read(net,c,b,carry,device) for k,b in more.items()}
        short = samples["short"]["modes"]
        change = effects(net,c,more["short"],device)
        assert all(z["end"]==short["full"]["end"] for z in change.values())
        disabled = {}
        if net.live and not previous:
            for label,book in {**regular,"third":more["short"],"longer":more["long"]}.items():
                disabled[label] = no_control(net,c,book,device)
        save_json(WORK/f"{TAG}_{tag}_{n}_extra.json",
                  dict(model=m,scores=samples,probes=change,flat=disabled) | (
                      {} if previous else dict(start=check_start(tag,n,m))),compact=True)
        print(clock(),tag,n,"extra samples recorded",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("earlier","evening","morning","exam","extra"))
    p.add_argument("names",nargs="+",choices=NAMES)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a = p.parse_args()
    setup()
    if a.mode in ("earlier","extra"):
        extra(a.names,a.device,a.mode=="earlier")
    else:
        from pulse_local import make
        if a.mode=="evening":
            from world_restart import evening
            evening(a.names,TAG,make,STEPS)
        elif a.mode=="morning":
            from world_restart import morning
            morning(a.names,TAG,make)
        else:
            exam(a.names,a.device,TAG,make,STEPS)
