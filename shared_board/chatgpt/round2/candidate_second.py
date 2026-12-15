"""B1x. Measure second held panels using the final package on every seed."""
from pathlib import Path
import argparse
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from candidate_extra import from_package,MouseStream,NAMES
from lessons import WORK,load_json
from project import Spoken
from train import setup
from captions import fresh as pictures
from picture_test import draw
from project_test import score
from polish_test import SALT as conversation,FURTHER
from alias_test import evaluate as aliases
from direct_test import SALT as links,fresh
from position_panels import SALT as position,sample
from spatial_test import evaluate as placement


@torch.inference_mode()
def extra(names,source,stage,device):
    loader = from_package(source)
    d,p = (load_json(WORK/f"{k}.json") for k in ("practice","panels"))
    for name in names:
        assert name in NAMES
        if stage in ("paper","all"):
            draw(name,Spoken(d),p,device,"B1x",loader,pictures)
            score(name,d,p,"sessions",device,"B1x",loader,MouseStream,conversation,FURTHER)
        if stage in ("links","all"):
            aliases(name,d,Spoken(d),device,"B1x",loader,MouseStream,links,fresh)
        if stage in ("layout","all"):
            placement(name,d,p,device,"B1x",loader,MouseStream,position,sample)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("paper","links","layout","all"))
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--source",required=True,choices=("J2","J2R"))
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    extra(a.names,a.source,a.stage,a.device)
