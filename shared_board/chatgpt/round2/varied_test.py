"""Q1R. Same model on familiar, new, interrupted and reordered visits."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from social_test import report,speak,evaluate,TICKS,B
from varied_panels import ORDER,cases,CODES
from varied_fit import broader
from alias_model import Linked
from lessons import WORK,load_json,save_json
from project import Spoken
from train import clock,setup


def restore_collections(records):
    # Only the grader uses the original column numbering. Nothing from
    # the mapping or trial key can enter an observation or update.
    return tuple([column[j] for j in np.argsort(ORDER)] for column in zip(*records))


def metrics(rows,records):
    y,done,move,press = restore_collections(records)
    s,e = report(rows,y,done,np.stack(move,1),np.stack(press,1))
    return s,[[row[j] for j in ORDER] for row in e]


@torch.inference_mode()
def exchange(name,d,p,device,source,prefix,loader=broader,session=Linked):
    c = Spoken(d)
    net,meta = loader(name,c,device,source)
    assert net.edit.continuous
    system = session(net,c)
    rows,h = cases(d,p,c,int(name[1]),True)
    start = clock()
    state = system.net.start(B)
    hand = state.voltage.new_full((B,2),63.5)
    records = []
    for idx in ORDER:
        q = [item["script"][idx][1] for item in rows]
        state,hand,y,done,path = speak(system,q,state,hand,ticks=TICKS)
        records.append((y,done,*[(path[:,:,j]>0).any(1).cpu().numpy() for j in (2,3)]))
    result,ex = metrics(rows,records)
    out = dict(name=name,source=source,meta=meta,started=start,ended=clock(),order=ORDER,
               inputs=h,score=result,examples=ex,continuous=True)
    save_json(WORK/f"{prefix}_{name}_order_result.json",out)
    print(clock(),prefix,name,"order recorded",flush=True)


def validate(d,p):
    for s in range(1,4):
        rows,h = cases(d,p,Spoken(d),s,True)
        no = np.zeros(B,bool)
        set1 = [(np.array([x["script"][i][2] for x in rows]),~no,no.copy(),no.copy()) for i in ORDER]
        perfect,ex = metrics(rows,set1)
        assert perfect["all"]["exact"]==B and perfect["all"]["sets"]==B//4
        assert all([x["turn"] for x in story]==[CODES[i] for i in ORDER] for story in ex)
        set1[ORDER.index(9)][1][0] = False
        set1[ORDER.index(7)][0][7] = "other"
        set1[ORDER.index(8)][3][2] = True
        marked,_ = metrics(rows,set1)
        assert marked["speech"]["other"]["exact"]==marked["speech"]["choice"]["exact"]==B-1
        assert marked["all"]["sets"]==B//4-2 and marked["hand"]["ink"]==1
        print(s,h,"correct order, count, hand and point losses")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--before",action="store_true")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{key}.json") for key in ("practice","panels")]
    if args.names==["check"]:
        validate(d,p)
    else:
        source,prefix = ("Q1","Q1Rb") if args.before else ("Q1R","Q1Rw")
        for name in args.names:
            evaluate(name,d,p,args.device,source,prefix,loader=broader,factory=cases)
            exchange(name,d,p,args.device,source,prefix)
