"""R1R. Live sampled dialogue, with no teacher for the earlier choice."""
from pathlib import Path
import os
import sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reply_retain import integrity,evaluate as social,cases
from reply_test import evaluate,checks
from echo_panels import fresh,SALT2
from echo_model import restore,Speaking
from echo_fit import STEPS
from project import Spoken
from train import setup
from lessons import load_json,WORK

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",choices=("R1Ru","R1R"),default="R1R")
    ap.add_argument("--stage",choices=("check","first","fresh","social","all"),default="all")
    args = ap.parse_args()
    device = "cpu" if args.stage=="check" else "cuda"
    setup(device)
    torch.use_deterministic_algorithms(True)
    d,p = [load_json(WORK/f"{q}.json") for q in ("practice","panels")]
    tag = args.prefix
    checks()
    for name in args.names:
        if args.stage in ("all","check"):
            integrity(name,Spoken(d),tag,restore,STEPS)
        if args.stage in ("all","first"):
            evaluate(name,d,device,tag,loader=restore,session=Speaking,include_long=True)
        if args.stage in ("all","fresh"):
            evaluate(name,d,device,tag,loader=restore,session=Speaking,include_long=True,
                     make=fresh,salt=SALT2,save_as=tag+"f")
        if args.stage in ("all","social"):
            social(name,d,p,device,tag,tag,restore,Speaking)
            social(name,d,p,device,tag,tag+"w",restore,Speaking,cases)
