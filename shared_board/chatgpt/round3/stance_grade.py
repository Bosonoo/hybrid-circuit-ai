"""R3CANVASR and R3SCOPER. Same scorer plus the spoken either/or task."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_window import (CODE,OUT,SCOPE,TAGS,N,PAIRS,Later,CHECKS,EITHER,CANVAS_SALTS,
                           Setting,Fresh,SCOPE_SALTS,UNKNOWN,deck,digest)
from stance_fit import CODE as LESSON
from canvas_report import read,write,replay,trail,stats,both,canvas,report as visit_report
from scope_report import report as effect_report


def chosen(items,lines,run):
    desired=canvas(items.picture).flatten(2)
    out=[]
    for j,trial in enumerate(run,4):
        correct=[]
        for i in range(N):
            marks,p,q,closed=replay(trial["actions"][i],trial["start"][i],
                                     trial["finish"][i],trial["active"][i])
            label=lines[i][j].answer
            expect=label.capitalize()+"." if label else UNKNOWN
            wanted=set(torch.where(desired[i,j]>0)[0].tolist())
            if not label:
                action=not trial["actions"][i] and closed and not wanted
            else:
                action=marks==wanted and closed and p==q==1
            correct.append(action and not trial["cap"][i] and trial["words"][i]==expect)
        out.append(correct)
    exact=both(np.array(out,float))
    return dict(first=exact[0],reverse=exact[1],refused=exact[2],joint=exact[:2].min(0))


def judge(doc,w,salt,style,intervals):
    record=doc["familiar"][f"{salt}_{style}"]
    lines,items=w
    assert record["proof"]==digest(*items)
    start=trail(record["initial"],[[24,24] for _ in range(N)])
    values={}
    for law in ("ordinary","cut"):
        data=record["trials"][law]
        assert len(data)==3
        trail(data,start)
        answers=chosen(items,lines,data)
        values.update({("" if law=="ordinary" else "cut_")+k:v for k,v in answers.items()})
    values["loss"]=values["joint"]-values["cut_joint"]
    meta=dict(model=doc["tag"][0],seed=int(doc["tag"][1]),salt=salt,style=style)
    return stats(values,meta,dict(joint=80,refused=90,loss=50),{},intervals)


def report():
    root=OUT/CODE
    rows=[]
    intervals=[]
    worlds={(s,k):deck(s,k) for s in CANVAS_SALTS for k in EITHER}
    def collect(doc):
        for (s,k),w in worlds.items():
            v=judge(doc,w,s,k,intervals)
            rows.append(v)
            print(doc["tag"],s,k,v["joint"],v["failed"])
    visit_report(code=CODE,lesson=LESSON,kind="I",salts=CANVAS_SALTS,styles=CHECKS,
                 cases=Later,extra=collect)
    write(root/"choice.csv",rows)
    write(root/"choice_intervals.csv",intervals)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--which",nargs="+",choices=("visit","scope","novel"),
                     default=["visit","scope","novel"])
    args=cli.parse_args()
    if "visit" in args.which:
        report()
    if "scope" in args.which:
        effect_report(SCOPE,Setting,SCOPE_SALTS,CODE)
    if "novel" in args.which:
        effect_report(SCOPE+"/fresh",Fresh,SCOPE_SALTS,CODE)
