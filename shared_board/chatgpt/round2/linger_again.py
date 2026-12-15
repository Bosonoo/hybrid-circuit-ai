"""CA1R. One fixed design returns to every original scoring procedure."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_fit import ORDER
from cascade_test import assess
from pulse_pair import observe
from cascade_paths import measure
from cascade_replay import show


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER)
    a = p.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        for f in (assess,observe,measure):
            f(n,"cpu","CA1R")
        if n=="C1":
            show("CA1R")
