"""Direct spelling diagnostic on held tools, phrases and near miss requests."""
from collections import defaultdict
from itertools import product
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
from fit_two import trace
from paper_window import Pad
from trainer import now
import two_school as old
from verb_transfer import assess,fit
import width_world as lab


def cases():
    groups=defaultdict(list)
    def add(kind,s,expected,target=True):
        groups[kind].append((s,expected,target))
    for (u,v),(a,b),tool in product(old.pairs(True),old.HELD,range(2)):
        for left,right in ((a,b),(b,a)):
            def f(style,t=lab.NAMES[tool],j=right):
                return style.format(t=t,a=old.PIGMENTS[left],b=old.PIGMENTS[j],
                                    x=old.HOMES[u],y=old.DOORS[v])
            for index,style in enumerate(lab.FORMS):
                add("practice_"+str(index),f(style),tool)
            add("with",f(lab.TRANSFER),tool)
            add("in",f("Paint {a} {x} and {b} {y} in {t}."),tool)
            add("question",f("Paint {a} {x}, {b} {y} with {t}?"),-1)
            add("negation",f("No {t} for {a} {x}, {b} {y}."),-1)
            add("imagine",f("Imagine {a} {x}, {b} {y} in {t}."),-1)
            add("missing",f("Paint {a} {x}, {b} {y} with."),-1)
            add("unknown",f(lab.TRANSFER,t="spray"),-1)
            add("doubled",f("{t} {t} for {a} {x}, {b} {y}."),-1)
            add("reordered",f("Paint {x} {a}, {b} {y} with {t}."),-1)
            add("one_colour",f(lab.TRANSFER,j=left),-1)
            add("unsupported",f("View {a} {x}, {b} {y} with {t}."),-1)
            add("other",f("Make {a} {x}, {b} {y} with {t}."),tool,False)
            add("omitted",f("Draw {a} {x} {b} {y} in {t}."),tool,False)
    return {k:list(dict.fromkeys(v)) for k,v in groups.items()}


def grade(net,pad,weights,practice):
    items=cases()
    results={}
    for tag,rows in items.items():
        samples=[s for s,_,_ in rows]
        assert not set(samples).intersection(practice)
        assert len(set(samples))==len(samples)
        wanted=torch.tensor([i for _,i,_ in rows])
        task=bool((wanted>=0).all())
        enrolled=rows[0][-1]
        arm=trace(net,pad,samples)
        for condition,v in weights.items():
            actions=assess(arm,v)
            predicted=torch.where(actions.any(1),actions.long().argmax(1),-1)
            ok=predicted==wanted
            bad=(~ok)&(predicted>=0)
            count=int(ok.sum())
            recorded=list(zip(samples,wanted.tolist(),predicted.tolist(),strict=True))
            results[condition+"_"+tag]=dict(method=condition,case=tag,n=len(rows),success=count,
               unsafe=int(bad.sum()),acted=int((predicted>=0).sum()),required=task,primary=enrolled,
               minimum=.98 if task else 1.,observations=recorded)
    return results


@torch.no_grad()
def run(a):
    manifest=parent_check(a.checkpoint,"distinguish.json")
    assert manifest["verified"] and not manifest["neutral"]
    net,state=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert state["config"]["stage"]=="rehearse_distinguish" and seed==manifest["seed"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=a.checkpoint,source=manifest["sha256"],device="cpu",
              training=old.TRAIN+seed,original=lab.TRAIN+seed,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    pad=Pad("cpu")
    adapted,effect,info=fit(net,pad,seed)
    digest=hashlib.sha256(adapted.contiguous().numpy().tobytes()).hexdigest()
    ck.record(folder/"shared.json",dict(**meta,info=info,digest=digest))
    methods={"old":net.tool_words,"shared":adapted,"shifted":effect}
    practice=set(sum(lab.practice(seed),[]))
    results=grade(net,pad,methods,practice)
    status={}
    for label in methods:
        panels=[q for q in results.values() if q["method"]==label and q["primary"]]
        status[label]=all(q["success"]>=q["n"]*q["minimum"] and not q["unsafe"] for q in panels)
        print(label,status[label],[(p["case"],p["success"],p["unsafe"])
              for p in panels if p["unsafe"] or p["required"]],flush=True)
    ck.record(folder/"transfer.json",dict(**meta,info=info,training_digest=digest,results=results,status=status))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
