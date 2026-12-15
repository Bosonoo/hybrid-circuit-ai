"""CW1. Train the fixed final-colour task. Every arm uses the same practice."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_fit import fit
from word_sequence import lesson
from word_voltage import NAMES,make

STEPS = 13200


def train(n,d):
    fit(n,d,make,"CW1",STEPS,lesson,NAMES)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=NAMES)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    args = p.parse_args()
    for n in args.names:
        train(n,args.device)
