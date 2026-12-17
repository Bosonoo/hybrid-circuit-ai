"""Same recorded-query control as V2WEAVE. Never calls the hand."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from barrier import Barrier
import cards
from fit_barrier import project
from weave_diag import examine


@torch.no_grad()
def assessment(net,pad,phrases):
    if isinstance(net,Barrier):
        return net.retina.evidence(project(net,pad,phrases))
    return examine(net,pad,phrases)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--models",nargs="+",default=["v2power","v2weave","v2bar","v2barr"])
    cards.project=assessment
    cards.run(cli.parse_args())
