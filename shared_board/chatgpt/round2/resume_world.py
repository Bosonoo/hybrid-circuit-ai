"""B1s. An unseen world is supplied once, with no programme or action cues."""
from pathlib import Path
import hashlib
import json
import sys

import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,words,Q,load_json
from scenes import scene,COLOURS
from guest_book import held,forbidden

FOLDER = WORK/"resume"
COUNT = 24
SALT = 850153
QUESTION = "What is my dog called?"
ANSWER = "Your dog's name is {v}."


def problem(seed):
    rng = np.random.default_rng([SALT,seed])
    choice = rng.permutation(np.arange(COUNT)%3)
    screen = scene(rng,COUNT,True)
    while True:
        bad = np.linalg.norm(screen.goals(choice)-screen.start,axis=1)<=60.
        if not bad.any():
            break
        patch = scene(rng,int(bad.sum()),True)
        for x,y in zip(screen,patch):
            x[bad] = y
    pixels = screen.raster(np.ones((COUNT,3),bool),"cpu").reshape(COUNT,128,128,3)
    rows = []
    for i,h in enumerate(choice):
        pair = []
        while len(pair)<2:
            chars = ["bcdfghklmnrstv","aeiou"]*6
            w = "".join(a[b] for a,b in zip(chars,rng.integers([len(a) for a in chars]))).capitalize()
            if held(w):
                pair.append(w)
        rows.append(dict(names=pair,request=f"Click {COLOURS[h]}.",goal=screen.goals(choice)[i].tolist(),
                         statements=[f"My dog is called {v}." for v in pair]))
    b = hashlib.sha256(json.dumps(rows,sort_keys=True).encode())
    b.update(screen.start.tobytes())
    b.update(pixels.numpy().tobytes())
    return rows,torch.from_numpy(screen.start),pixels,b.hexdigest()


def check():
    from project import Spoken
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    previous = forbidden(d,c)|set(load_json(WORK/"panels.json")["known"])
    seen = set()
    for seed in (1,2,3):
        rows,starts,display,fp = problem(seed)
        assert len(rows)==COUNT and display.shape==(COUNT,128,128,3)
        assert all(sum(v in words(x["request"]) for x in rows)==COUNT//3 for v in COLOURS)
        for r,xy in zip(rows,starts):
            assert torch.dist(xy,torch.tensor(r["goal"]))>60.
            assert not any(t%2 for t in r["goal"])
            for q,v in zip(r["statements"],r["names"],strict=True):
                assert v.lower() not in previous|seen and v not in c.out
                assert len(v)==12 and held(v) and len(words(q))<=Q
                assert words(q).count(v)==1
                seen.add(v.lower())
        assert fp==problem(seed)[3]
        print(seed,fp)
    print(len(seen),"new names in",3*COUNT,"pairs")


if __name__=="__main__":
    check()
