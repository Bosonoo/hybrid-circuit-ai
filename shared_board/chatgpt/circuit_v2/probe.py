"""Diagnostic only. Which charged contacts enable another character?"""
import json
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from companion import Circuit
from core import Charge
from checks import Rehearse
import release

PARTS = ("","lread","v_in","v1","v2","v3","v4","vo","v_in v1","v_in v1 lread",
         "v_in v1 v2","v_in v1 v2 lread","v1 v2 lread","v_in v1 v2 lread v3",
         "v_in v1 v2 lread v3 v4 vo")


@torch.no_grad()
def probe(seed, ticks=512):
    old=release.legacy()
    torch.manual_seed(seed)
    net=Circuit(seed).eval()
    wire=Rehearse(net)
    pairs=[("My dog's name is Rex.","What is my dog's name?"),
           ("I live in Tamworth.","Where do I live?"),
           ("My favourite colour is blue.","What is my favourite colour?"),
           ("The ball is under the left cup.","Where is the ball?")]
    results=[]
    for first,next_line in pairs:
        _,q=old.say_on(wire,[first],net.initial(1).charges)
        goal=old.say_on(wire,[next_line],q)[0][0]
        live=q
        for i in range(0,ticks,128):
            live=net.core(torch.zeros(1,min(128,ticks-i),160),live)[0]
        # Repeat for every group. Replace only the stated contacts.
        start=Charge(*(torch.cat([a if name in part.split() else b for part in PARTS])
                       for name,a,b in zip(Charge._fields,q,live)))
        x=torch.tensor(old.dw.encode("Q: "+next_line+"\nA: "),dtype=torch.long)[None].expand(len(PARTS),-1)
        y,q1=wire.run(x,start)
        char=y[:,-1].argmax(-1)
        complete=[]
        for j in range(46):
            complete.append(char)
            y,q1=wire.run(char[:,None],q1)
            char=y[:,0].argmax(-1)
        lines=[]
        for row in torch.stack(complete,1).tolist():
            lines.append(old.dw.decode(row[:row.index(0) if 0 in row else len(row)]))
        results.append(dict(told=first,prompt=next_line,immediate=goal,after=lines))
    return dict(seed=seed,ticks=ticks,columns=PARTS,results=results,
                correct=[sum(row["after"][i]==row["immediate"] for row in results) for i in range(len(PARTS))])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ticks",type=int,default=512)
    ticks=parser.parse_args().ticks
    torch.set_num_threads(2)
    a=[]
    for s in (1,2,3):
        a.append(probe(s,ticks))
        print(s,a[-1]["correct"],flush=True)
    p=release.HOME/("quiet_probe.json" if ticks==512 else f"quiet_probe{ticks}.json")
    with p.open("x") as f:
        json.dump(a,f,indent=1)
