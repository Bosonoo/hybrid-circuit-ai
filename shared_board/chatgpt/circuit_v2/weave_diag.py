"""Privileged scores. The existing recorded reader or perfect print provides the text."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import cards
from weave import Weave,replay

old=cards.project


@torch.no_grad()
def examine(net,pad,phrases):
    if isinstance(net,Weave):
        return net.retina.evidence(replay(net,pad,phrases))
    return old(net,pad,phrases)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--models",nargs="+",default=["v2power","v2split","v2weave"])
    cards.project=examine
    cards.run(parser.parse_args())
