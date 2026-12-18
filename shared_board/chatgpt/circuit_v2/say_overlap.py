"""Privileged spelling audit of the held decision set. No model access."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import re
import say_school as school
import checkpoint as ck
from trainer import now


def boundaries(text):
    # As in the sender: delimiter after a word, then any remaining
    # delimiters each take one turn (for example comma followed by space).
    events=re.findall("[a-z']*[^a-z']",text.casefold())
    assert "".join(events)==text.casefold()
    return tuple(events)


def coverage(training):
    singles={1:set(),2:set()}
    pairs={1:set(),2:set()}
    for q,k,j,i in training:
        if k in singles:
            e=boundaries(q)
            singles[k].update(e)
            pairs[k].update(zip(("",)+e,e))
    return singles,pairs


def gaps(support,q,k):
    singles,pairs=support
    t=boundaries(q)
    return sum(a not in singles[k] for a in t),sum(
        (a,b) not in pairs[k] for a,b in zip(("",)+t,t))


def audit(name):
    data=school.build()
    support=coverage(data["train"])
    rows=[]
    for stage in ("held","new","combine"):
        for kind in (1,2):
            candidates=[q for q,k,*_ in data[stage] if k==kind]
            stats=[gaps(support,q,kind) for q in candidates]
            rows.append(dict(stage=stage,kind=school.ROLES[kind],n=len(candidates),
                unseen=sum(u>0 for u,p in stats),new_pair=sum(p>0 for u,p in stats),
                misses=[q for q,(u,p) in zip(candidates,stats) if p or u]))
    failed=[]
    seen=set()
    for i in (1,2,3):
        for method in ("circuit","gru"):
            folder=ck.private("v2say"+method+str(i))
            ref=json.loads((folder/"say_fit.json").read_bytes())
            assert ref["cases"]=={k:school.fingerprint(v) for k,v in data.items()}
            seen.clear()
            for stage in ("held","new","combine","guard"):
                z=ref["scores"][method][stage]
                for error in z["errors"]:
                    kind=school.ROLES.index(error["heard"])
                    if kind not in (1,2) or error["text"] in seen:
                        continue
                    seen.add(error["text"])
                    u,p=gaps(support,error["text"],kind)
                    failed.append(dict(stage=stage,seed=i,model=method,unseen=u,new_pair=p,**error))
    target=ck.private(name)
    target.mkdir(exist_ok=False)
    ck.record(target/"say_gaps.json",dict(at=now(),usd=0,os_input=False,privileged=True,
               sources=ck.source(),eligible=rows,failed=failed))
    print(rows,flush=True)
    for i in (1,2,3):
        for model in ("circuit","gru"):
            a=[x for x in failed if x["seed"]==i and x["model"]==model]
            print(i,model,len(a),sum(x["unseen"]>0 for x in a),sum(x["new_pair"]>0 for x in a),
                  sum(x["confidence"]>.999 for x in a),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    audit(p.parse_args().name)
