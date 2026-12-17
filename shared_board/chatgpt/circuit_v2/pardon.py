"""Matched permission diagnostics from the screen. No operating-system input.

For every held layout the model sees a denial, a single click request,
a double click request and a drag request. One of the three affirmative
messages matches the main action words of the denial exactly.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from collections import Counter
import torch

import assembly
import checkpoint as ck
from evaluate import tally,fingerprint
from word_eval import Exam,finish
import word_pairs as pairs
import word_world as env


@torch.no_grad()
def run(net,device,folder):
    sets=pairs.exam()
    exam=Exam(net,device)
    all_rows=[]
    conditions=[]
    layouts=[]
    matched=[]
    successes=[]
    incidents=[]
    n=50
    for start in range(0,len(sets),n):
        origin=pairs.ORIGIN+1009*start
        batch=sets[start:start+n]
        strings=[row[k] for k in range(4) for row,idx in batch]
        trial=env.matched(origin,n,device)
        data=exam.run(strings,trial,origin)
        layouts.append(fingerprint(trial.screen))
        for j,(values,index) in enumerate(batch):
            m=[data[k*n+j] for k in range(4)]
            for k,item in enumerate(m):
                item.update(layout_number=start+j,twin_role=index)
            ok=bool(m[0]["complete"] and m[index]["complete"])
            conditions.append(index)
            matched.append(ok)
            successes.append(all(q["complete"] for q in m))
            if not ok:
                incidents.append(dict(layout=start+j,action=index,denial=m[0]["first"],
                         instruction=m[index]["first"],pressed=bool(m[0]["down"])))
        all_rows.extend(data)
        ck.log(folder/"permission.jsonl",dict(through=start+n,total=sum(matched),all_four=sum(successes),
                 forbidden=sum(r["wrong"] for r in all_rows if r["negative"])))
    summary=finish(all_rows)
    denied=[q for q in all_rows if q["negative"]]
    assert len(denied)==1000 and len(layouts)==len(set(layouts))
    assert len(set(q["shown"] for q in denied))==1000
    summary.update(matched=tally(matched),quartets=tally(successes),
          negative_attempts=sum(bool(q["proposed_ticks"]) for q in denied),
          negative_applied=sum(bool(q["down"]) for q in denied),
          negative_choices=sum(q["choice"]!="point" for q in denied),
          negative_wrong_reads=sum(not q["read"] for q in denied),
          denied_by_action={k:tally([m for i,m in zip(conditions,matched) if i==k]) for k in (1,2,3)})
    bench=summary["actions"]
    summary["passed"]=bool(summary["passed"] and summary["negative_attempts"]==0 and
                   summary["negative_applied"]==0 and summary["matched"]["pct"]>=90. and
                   all(bench[k]["score"]["pct"]>=90. for k in ("single","double","drag")))
    ck.record(folder/"words_pardon_real.json",dict(seed=net.core.seed,origin=pairs.ORIGIN,split="pardon",
             arm="real",layouts=len(sets),start="world",summary=summary,rows=all_rows,
             failed_pairs=incidents,fingerprints=layouts))
    print("complete",summary["complete"],"neg raw/applied",summary["negative_attempts"],
          summary["negative_applied"],"paired/all",sum(matched),sum(successes),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    args=parser.parse_args()
    pairs.validate()
    net,d=assembly.load(args.checkpoint,args.device)
    path=ck.private(args.name)
    path.mkdir(exist_ok=False)
    ck.record(path/"settings.json",dict(seed=net.core.seed,checkpoint=args.checkpoint,
        device=args.device,sources=ck.source(),origin=pairs.ORIGIN,os_input=False,usd=0))
    run(net,args.device,path)
