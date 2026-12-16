"""R3YD. Examiner-provided correction signals to the T version of v1.1."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_test import (Player,build,Lines,signature,visit,save,OUT,verify_base,checksum)
from topic_cases import ROLES,PEOPLE
from topic_report import write

SITE=OUT/"R3YD"
N=64
SEEDS=(148429,832171)
CONTROL=("Plain","Marked","Always","Local")


def scenes(seed,mode):
    r=random.Random(seed)
    data=[]
    for _ in range(N):
        a,b,c=r.sample(ROLES,3)
        x,y,z=r.sample(PEOPLE[24:],3)
        def state(role,value,editing=False):
            tag="edit" if editing else "initial"
            text=f"{role}'s name is {value}."
            lead="Actually, my " if mode=="Always" or (mode=="Marked" and editing) else "My "
            return lead+text,"Okay, your "+text,tag,0
        def ask(role,value,tag):
            return (f"What is my {role}'s name?",
                    "I don't know." if not value else f"Your {role}'s name is {value}.",tag,0)
        intro=[state(a,x),state(b,y)]
        r.shuffle(intro)
        data.append(intro+[ask(a,x,"first"),state(a,z,True),ask(a,z,"new"),
                     ask(b,y,"neighbour"),ask(c,None,"absent"),ask(a,z,"late")])
    return data


class Examiner(Lines):
    def __init__(self,panel,treat):
        super().__init__(panel)
        self.treat=treat
        self.keys=[]

    def __call__(self,player,position,replies,step):
        before=[len(x) for x in self.codes]
        super().__call__(player,position,replies,step)
        selected=[i for i,was in enumerate(before) if self.treat[i] and
                  len(self.codes[i])>was and was in (0,1,3)]
        if selected:
            chosen=[self.codes[i][-1] for i in selected]
            player.state[6].view(len(before),8,6144)[selected,chosen,:]=.5
            self.keys.extend(selected)


def run(seed,device):
    verify_base(seed)
    plan=[(salt,m) for salt in SEEDS for m in CONTROL]
    groups=[scenes(s,m) for s,m in plan]
    panel=[v for group in groups for v in group]
    signal=[m=="Local" for _,m in plan for _ in range(N)]
    for f in "CG":
        tag=f+str(seed)
        model=build(tag,device,True)
        hook=Examiner(panel,signal)
        raw={}
        def read(a,b):
            raw.update(said=a,capped=b)
        with torch.inference_mode():
            r=visit(Player(model,len(panel)),panel,hook=hook,collect=read)
        assert sorted(hook.keys)==[i for i,t in enumerate(signal) for _ in range(3) if t]
        doc=dict(tag=tag,proof=signature(panel),selector=checksum(model.router),data=[])
        for i,(salt,mode) in enumerate(plan):
            cut=slice(i*N,(i+1)*N)
            doc["data"].append(dict(salt=salt,mode=mode,outcomes=r["outcomes"][cut],
                               codes=hook.codes[cut],**{k:v[cut] for k,v in raw.items()}))
        save(SITE/(tag+".json"),doc)
        print("recorded",tag,flush=True)


def report():
    rows=[]
    for s in (1,2,3):
        verify_base(s)
        for f in "CG":
            tag=f+str(s)
            saved=json.loads((SITE/(tag+".json")).read_text())
            assert saved["tag"]==tag
            assert saved["selector"]==json.loads((OUT/"R3FR"/(tag+"_word.json")).read_text())["final"]
            sets=saved["data"]
            assert [(a["salt"],a["mode"]) for a in sets]==[(k,m) for k in SEEDS for m in CONTROL]
            assert saved["proof"]==signature([v for group in sets for v in scenes(group["salt"],group["mode"])])
            for panel in sets:
                salt,mode=panel["salt"],panel["mode"]
                story=scenes(salt,mode)
                checks=[]
                for world,reply,caps,bits in zip(story,panel["said"],panel["capped"],panel["outcomes"],strict=True):
                    ok=[int(q[1]==a and not b) for q,a,b in zip(world,reply,caps,strict=True)]
                    assert bits=="".join(map(str,ok))
                    stale=any(reply[j]==world[2][1] and not caps[j] for j in (4,7))
                    checks.append([ok[0]*ok[1],ok[2],ok[3],ok[4],ok[5],ok[6],ok[7],
                                   ok[4]*ok[7],min(ok),int(stale),int(ok[3] and stale)])
                fields="initial first edit new neighbour absent late revised complete stale said_then_stale".split()
                pct=dict(zip(fields,100*np.array(checks).mean(0),strict=True))
                passed=all(pct[k]>=90 for k in ("first","revised","neighbour","absent")) and pct["complete"]>=80
                rows.append(dict(model=f+mode,seed=s,salt=salt,**pct,passed=int(passed)))
    write(SITE/"per_panel.csv",rows)
    print("recounted",len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",nargs="+",type=int)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--report",action="store_true")
    op=cli.parse_args()
    torch.set_num_threads(2 if op.device=="cpu" else 1)
    for s in op.seed or []:
        run(s,op.device)
    if op.report:
        report()
