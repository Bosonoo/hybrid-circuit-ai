"""Evaluate both the original F1 and a new set of wording and value draws."""
import sys
from pathlib import Path
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json
from project import Spoken
from polish import precise
from train import setup
from refer_test import test
from contrast_panels import FRESH,confirm


def extended(name,d,p,k,device,prefix,loader,system):
    # No new weights, just a different set of test problems.
    def same(name,c,device,folder):
        assert folder==prefix+"f"
        return loader(name,c,device,prefix)
    test(name,d,p,k,device,prefix+"f",same,system,**FRESH)


def run(names,stage,device):
    from project import StudioStream
    setup(device)
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    if stage=="check":
        from contrasts import Contrasts
        c = Spoken(d)
        ds = Contrasts(d,c)
        confirm(d,p,ds,c)
        return
    modes = dict(all=["sessions","pictures","retention","follow"],cpu=["language","memory"])
    for name in names:
        for k in modes.get(stage,[stage]):
            test(name,d,p,k,device,"F1R")
            if k in ("follow","memory"):
                extended(name,d,p,k,device,"F1R",precise,StudioStream)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    run(args.names,args.stage,args.device)
