"""One new set of six panels for Z1R. The training path does not import this."""
from pathlib import Path
from itertools import permutations, product
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compose_panels import (KNOWN,RESERVE,forms_check,N,DEPTH,new_names,vocabulary,stories)
from compose_test import SALT,evaluate,setup,WORK,load_json,Spoken

FRESH = 570319
OTHER = (
    ("I chose to name my {p} {x}.","I gave my {p} the name {x}.",
     "The name I picked for my {p} is {x}.","When I call my {p} I say {x}."),
    ("Let me correct the name of my {p}. It is {x}.","Change my {p}'s name to {x}.",
     "I made a mistake. My {p} is called {x}.","My {p}'s name should be {x}."),
    ("Use {x} to stand for {y}.","In the code let {x} mean {y}.",
     "Put {x} in the place of {y}.","I will say {x} when I mean {y}.",
     "If you hear {x} it stands for {y}.","My way of saying {y} is {x}."),
    ("What colour is the name of my {p} code for?",
     "Can you give me the colour for my {p}'s name?",
     "Which colour goes with the name I gave my {p}?",
     "What colour does my {p}'s name represent?"),
    ("Can you point at the colour for the name of my {p}?",
     "Find the spot for the colour I mean by my {p}'s name.",
     "Go to the spot that stands for my {p}'s name.",
     "Move to the colour I coded with my {p}'s name."))


def older(d):
    # Reproduce the name draws, including the RNG state left by balancing.
    used = set()
    for seed in (1,2,3):
        for k,h in DEPTH.items():
            c = Spoken(d)
            rng = np.random.default_rng([SALT,seed,ord(k)])
            n = N//(4 if k=="D" else 2)
            cols = list(product(permutations(range(3),2),range(2),range(2),range(2)))*(n//48)
            rng.shuffle(cols)
            used.update(w.lower() for w in new_names(rng,d,c,n*(3*h+2),vocabulary(d,c)))
    return used


def build_for(d):
    total = forms_check(d,OTHER,tuple(x+y for x,y in zip(KNOWN,RESERVE)))
    prior = older(d)
    print(total,"distinct utterance forms.",len(prior),"earlier names excluded.",flush=True)
    def build(k,seed,data,c,salt):
        assert salt==FRESH
        group = stories(k,seed,data,c,salt,OTHER,prior)
        assert all(w.lower() not in prior for g in group[0] for w in g["key"][:-1])
        return group
    return build


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    build = build_for(d)
    if args.runs==["check"]:
        for seed in (1,2,3):
            for k in DEPTH:
                sample,_,fingerprint = build(k,seed,d,Spoken(d),FRESH)
                assert len(sample)==N and fingerprint!=stories(k,seed,d,Spoken(d))[2]
        print("Fresh Z1R panels checked")
    else:
        for name in args.runs:
            for tag in ("Z1R","Z1Ru"):
                evaluate(name,d,args.device,tag+"n",tag,salt=FRESH,build=build)
