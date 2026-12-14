"""J1R remeasurement and two reserved instruction sets. No selection."""
import argparse
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, load_json
from scenes import COLOURS, NAMED
from train import setup
import world
from steadier import Steady, MORE, objective, build, load_revision

FRESH = ("Would you move over to {v} for me?", "Please touch the spot that is {v}.",
         "Will you reach the {v} one now?", "Go over to the {v} target, please.",
         "Can you take the mouse to {v}?", "Move the mouse to {v} for me.")


def check(d):
    c = Codec(d)
    data = Steady(d,c)
    table = torch.tensor(c.points())
    practice = set(q.lower() for q,a,_ in d["ordinary"])
    practice |= {q.format(v=v).lower() for q in NAMED+MORE for v in COLOURS}
    held = {q.format(v=v).lower() for q in FRESH+world.NEW for v in COLOURS}
    assert not practice.intersection(held) and len(held)==36
    for seed in (1,2,3):
        common = data.batch(seed,1222,True,"cpu",table)
        all_x = data.batch(seed,1222,False,"cpu",table)
        for m,z in zip(common[:4],all_x[:4]):
            assert m.equal(z[:32])
        assert all_x[2].any(1).sum()==64 and all_x[2][-16:].sum()==0
    for arm in "CG":
        net = build("joint",arm+"1",c,"cpu",True)
        loss = objective(net,"joint",all_x)
        loss.sum().backward()
        assert loss.isfinite().all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters() if p.requires_grad)
    print("Practice pairing, gradients and wording split checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--stage",choices=["world","language","check"],default="world")
    args = ap.parse_args()
    setup(args.device)
    d, p = load_json(WORK/"practice.json"), load_json(WORK/"panels.json")
    if args.stage=="check":
        check(d)
    else:
        for name in args.runs:
            world.test(name,d,p,args.stage,args.device,"J1R",load_revision,FRESH)
            if args.stage=="world":
                world.test(name,d,p,"world",args.device,"J1Rp",load_revision,world.NEW)
