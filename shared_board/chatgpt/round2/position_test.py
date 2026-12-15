"""O1R. Second spatial measurement. The first uses the unchanged O1 grader."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from position_panels import sample,SALT
from spatial_test import evaluate
from spatial_model import load
from lessons import WORK,load_json
from train import setup


def parent(name,c,device,prefix):
    assert prefix=="O1Rf"
    return load(name,c,device,"O1R")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    for name in a.names:
        evaluate(name,d,p,a.device,"O1Rf",loader=parent,salt=SALT,generator=sample)
