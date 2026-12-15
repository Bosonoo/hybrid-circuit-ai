"""CW1R. Never train on these new wordings or on the first test."""
from pathlib import Path
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_repeat import PRACTICE,CONDITIONS,STEPS,initial,NAMES
from word_trials import COUNT,RESERVED,episodes,verify,exclude,PANELS
from word_test import run,endpoint,save_json,WORK,clock
from word_fit import STEPS as ORIGINAL

FRESH = (
    ("{n} picked the colour {c} today .","today {n} chose the colour {c} .",
     "for {n} the colour is {c} .","{n} now likes the colour {c} ."),
    ("{n} now picked {c} instead .","no , {n} chose {c} .",
     "actually make that {c} for {n} .","for {n} the new choice is {c} ."),
    ("what colour does {n} like ?","which colour did {n} pick today ?",
     "what is the colour for {n} now ?","what did {n} choose instead ?"))
SALT = 740523
VERSIONS = ("CW1",)+CONDITIONS


def new(seed,p):
    return episodes(seed,p,FRESH,SALT,COUNT)


DRAWS = {"old":episodes,"new":new}


def validate():
    exclude(RESERVED,PRACTICE)
    exclude(FRESH,PRACTICE+RESERVED)
    verify()
    verify(FRESH,SALT,COUNT)


def score(n,tag):
    print(clock(),tag,n,"scoring repetitions",flush=True)
    net,m = endpoint(n,"cpu",tag,initial,ORIGINAL if tag=="CW1" else STEPS)
    both = {k:{p:run(net,int(n[1]),p,f) for p in PANELS} for k,f in DRAWS.items()}
    save_json(WORK/f"CW1R_{tag}_{n}_result.json",dict(meta=m,tests=both))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=VERSIONS+("check",))
    p.add_argument("names",nargs="*")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.tag=="check":
        validate()
    else:
        assert a.names and set(a.names)<=set(NAMES)
        for n in a.names:
            score(n,a.tag)
