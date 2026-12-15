"""J2R. A second demonstration of each held-world task and a matched prohibition."""
import argparse
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q,words,load_json,save_json,WORK
from contact_panels import N,PANELS,LATENCY,RESERVE,world
from contact_book import PRESS,POINT,HOLD,COLOURS
from contact_test import measure,earlier,load,MouseStream,LayoutStream,Spoken,setup,clock
from pressure_course import expansion,norm,forms

FRESH = (
  ("Would you click on the {v} target for me?","Make a click on {v}, please.",
   "I'd like a click on the {v} spot.","Can you click the {v} one now?",
   "Use the mouse and click {v}.","Give the {v} button one click.",
   "Please press the one that's {v}.","Could you select {v} for me?",
   "Go over to the {v} spot and click it.","Will you click on {v} just once?",
   "Please click whichever button is {v}.","I'd like you to press the {v} one."),
  ("Would you point at the {v} spot for me?","Could you move to the {v} one now?",
   "Hold the pointer over {v}.","Can you reach the button in {v}?",
   "Move over to {v}, please.","Position the mouse over the {v} spot.",
   "Could you stop at the {v} one?","Let the pointer rest over the {v} target.",
   "Can you go to the {v} button for me?","I'd like you to hover over {v}.",
   "Go over to the one that's {v}.","I'd like the mouse on {v}."))
NEGATE = (
  ("For now, ","click on {v}."),("At the moment, ","click the {v} button."),
  ("This time around, ","press the {v} button."),("In this case, ","click on the {v} spot."),
  ("For this turn, ","click the {v} target."),("On this screen, ","press {v}."),
  ("In this round, ","click the {v} one."),("On this turn, ","click {v}."),
  ("For this round, ","click on the {v} button."),("For this test, ","press the {v} one."),
  ("For the moment, ","click on the {v} target."),("Right now, ","click {v}."))
SALT = 782311
SOURCES = ("Z1R","J2","J2R")


def pairs():
    return tuple(tuple(a+(("do not " if i%2==0 else "don't ") if stop else "")+b
                       for i,(a,b) in enumerate(NEGATE)) for stop in (False,True))


def test_world(p,kind,seed):
    if kind!="N":
        return world(p,kind,seed,SALT,FRESH)
    row = world(p,"N",seed,SALT)
    order = np.random.default_rng([SALT,seed,137]).permutation(np.arange(N)%len(NEGATE))
    colors = np.array(COLOURS)[row.hue[:N]]
    lines = [group[j].format(v=v) for group in pairs() for j,v in zip(order,colors)]
    h = hashlib.blake2b(json.dumps(lines).encode(),digest_size=16)
    for v in (*row.screen,row.hue,row.visible,row.shift,row.styles,row.pixels):
        h.update(v[:N].tobytes())
    return row._replace(lines=lines,digest=h.hexdigest())


def check(p):
    old = {norm(t) for g in (PRESS,POINT,HOLD,*expansion(),forms()[2]) for t in g}
    blocks = [set(map(norm,part)) for part in (*RESERVE,*FRESH,*pairs())]
    assert all(len(b)==12 and not old&b for b in blocks),[old&b for b in blocks]
    assert len(set.union(*blocks))==sum(map(len,blocks))
    for seed in (1,2,3):
        for k in (*PANELS,"N"):
            row = test_world(p,k,seed)
            assert all(len(words(t))<=Q for t in row.lines)
            assert all(np.array_equal(v[:N],v[N:]) for v in (*row.screen,row.hue,row.visible,row.pixels))
            assert not (row.screen.xy%2).any()
            if k=="N":
                assert len(set(row.lines[:N]))>=12
                for i,(yes,no) in enumerate(zip(row.lines[:N],row.lines[N:])):
                    assert yes==no.replace("do not ","").replace("don't ","") and yes!=no
                    assert COLOURS[row.hue[i]] in words(yes)
            assert row.digest!=world(p,"F" if k=="N" else k,seed).digest
    print("Three paired held worlds per exam. Independent wording, role, position and delay checks passed.")


@torch.inference_mode()
def run(name,d,p,device,source):
    assert source in SOURCES and name in {a+j for a in "CG" for j in "123"}
    c = Spoken(d)
    base = source=="Z1R"
    net,m = (earlier if base else load)(name,c,device,source)
    agent = (LayoutStream if base else MouseStream)(net,c)
    result = dict(name=name,started=clock(),meta=m,source=source,salt=SALT,
                  trial=LATENCY,added=not base)
    examples = {}
    for kind in (*PANELS,"N"):
        row = test_world(p,kind,int(name[1]))
        # Both sides of N are played identically to a static display on W.
        # Ignore the point score on N. It is replaced with complete quiet.
        r,ex = measure(agent,"W" if kind=="N" else kind,row)
        if kind=="N":
            r["instructions"] = row.lines
        result[kind],examples[kind] = r,ex
    result["ended"] = clock()
    tag = "JN_"+source+"_"+name
    save_json(WORK/f"{tag}_examples.json",examples,compact=True)
    save_json(WORK/f"{tag}_result.json",result,compact=True)
    print(clock(),source,name,"fresh exams recorded",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source",choices=(*SOURCES,"check"))
    ap.add_argument("names",nargs="*")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    setup(a.device)
    if a.source=="check":
        check(p)
    else:
        assert a.names
        for name in a.names:
            run(name,d,p,a.device,a.source)
