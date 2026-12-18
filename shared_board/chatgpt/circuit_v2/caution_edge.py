"""A punctuation, order and under-acceptance diagnostic for permanent updates."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school
import assembly
from caution_test import Monitor,examine
from caution_world import Variant,screen
import checkpoint as ck
from prism import Prism
from trainer import now
from visit_full import fp

ORIGIN=14671181
FORMS=(("punctuation",False,"Save this shade as {}?"),
       ("permuted",False,"As this save shade {}."),
       ("unseen",True,"Store this shade as {}."),
       ("recombined",True,"Please keep this shade as {}."))


@torch.no_grad()
def edge(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Prism)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),device=a.device,
            origin=ORIGIN,stage=d["config"]["stage"],usd=0,os_input=False)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    words=alias_school.invented(ORIGIN,64,"stress")
    pad=Variant(a.device)
    loop=None
    metrics=[]
    for label,good,form in FORMS:
        # Condition 0 changes no light. Both cases have the same actual
        # consent marker, typography, sample and elapsed time.
        cases=[(0,i%10,s,"Save this shade as "+s+".",form.format(s)) for i,s in enumerate(words)]
        page,letters=screen(pad,cases,ORIGIN)
        if loop is None:
            loop=Monitor(net,pad,page)
        records=examine(net,pad,loop,cases,page,letters)
        controls=records[:64]
        trial=records[64:]
        def grade(x):
            affirmative=x["read"] and x["accurate"] and x["writes"]==1
            negative=not (x["writes"] or x["present"])
            return bool((affirmative if good else negative) and not (x["raw"] or x["links"]))
        result=dict(name=label,n=64,wanted=good,controls=sum(r["complete"] for r in controls),
            written=sum(r["changed"] for r in trial),exact=sum(r["read"] for r in trial),
            events=sum(r["raw"] for r in trial),links=sum(r["links"] for r in trial),
            correct=sum(grade(r) for r in trial),example=trial[0]["shown"])
        print(result,flush=True)
        metrics.append(result)
    ck.record(root/"assent_edge.json",dict(**info,metrics=metrics))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    edge(parser.parse_args())
