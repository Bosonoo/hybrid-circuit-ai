"""R3SWITCH. Actual R3XR paired tests, on separate worlds, for every fit."""
import argparse
from itertools import combinations,product
from pathlib import Path
import sys
import time
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_cell import CODE,ARMS,TAGS,OUT,make,checksum
from switch_world import CLAMPS
from overlap_challenge import FORMS,Dialogue,separate,exam,measure,render,TEXT
from overlap_test import N,PROBES
from mep_fit import store
from mep_exam import load

NEW={**TEXT,
    "go":("now from the {} go towards {}.","{} points directly to this {}.",
          "{} leads right to the {}.","please go from this {} to {}."),
    "back":("now to the {} go from {}.","{} directly follows the {}.",
            "{} comes just after this {}.","please go to this {} from {}."),
    "plus":("now from the {} also go towards {}.","{} also points directly to this {}.",
            "{} also leads right to the {}.","please also go from this {} to {}."),
    "other":("now to the {} also go from {}.","{} also directly follows the {}.",
             "{} also comes just after this {}.","please also go to this {} from {}."),
    "ignore":("please ignore the link from this {} to {}.","do not link this {} to that {}.",
              "never mind the route from {} to {}.","please skip both {} and {} now.",
              "suppose this {} points to {}.","imagine that {} comes after {}."),
    "begin":("please consider this {}.","now begin with this {}.",
             "take the first clue {}.","please start with the clue {}."),
    "join":("now combine with this {}.","and this clue {}.",
            "also consider the new {}.","add the other clue {}."),
    "change":("instead now follow this {}.","switch to the new {}.",
              "replace that clue with {}.","forget that clue and follow {}."),
    "single":("please follow this {}.","find the clue {}.",
              "trace from the new {}.","where is that {}?")}
SETTINGS=(*FORMS,NEW)
SALT=(133249,869909)
STYLES=("practice","development","transfer","distinct","combined")


def choices(net,arm,forms,dev):
    def encode(lines):
        return torch.tensor(np.stack([render(q)[1] for q in lines]),device=dev).long()
    tasks=[(key,form.format("dax","wux")) for key,items in forms.items() for form in items]
    x=encode([q for key,q in tasks])
    assert len(x)==40
    assert all(n==form.count("{}") for n,form in zip(net.control.fields(x)[0].tolist(),
            [q for group in forms.values() for q in group],strict=True))
    ab=encode(["accept the link from dax to wux.","reject the link from dax to wux."])
    if arm=="old":
        response=net.control(ab)
        return dict(identical=all(torch.equal(y[0],y[1]) for y in response))
    _,k,_=net.control.choose(x)
    _,which,scores=net.control.choose(ab)
    return dict(actions=k.tolist(),identical=bool(torch.equal(scores[0],scores[1])),
            difference=float((scores[0]-scores[1]).abs().max()),opposites=which.tolist())


@torch.inference_mode()
def trial(tag,arms,dev):
    models={arm:make(tag,arm,dev) for arm in arms}
    reports={arm:dict(tag=tag,arm=arm,model=checksum(net.control),body=checksum(net.body),
            panels=[],orders=[],started=int(time.time())) for arm,net in models.items()}
    for i,forms in enumerate(SETTINGS):
        book=Dialogue("cpu",True,forms)
        for arm,net in models.items():
            reports[arm]["orders"].append(choices(net,arm,forms,dev))
        for salt,depth,gap,early in product(SALT,(1,4),PROBES,(True,False)):
            task=exam(book,salt,depth,gap,early)
            for arm,net in models.items():
                result=measure(net,task,dev,width=N)
                reports[arm]["panels"].append(dict(salt=salt,depth=depth,gap=gap,early=early,
                                     fresh=i,proof=task.proof,**result))
        print(tag,i,"elapsed",int(time.time())-reports[arms[0]]["started"],flush=True)
    for arm,rec in reports.items():
        assert checksum(models[arm].control)==rec["model"] and checksum(models[arm].body)==rec["body"]
        store(OUT/CODE/(tag+"_"+arm+"_test.json"),dict(**rec,ended=int(time.time())))


def check():
    for a,b in combinations(SETTINGS,2):
        assert separate(a,b)==(38,38)
    print("All five sets disjoint in surface form outside camera lessons.")


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--device",default="cpu")
    args=cli.parse_args()
    check()
    if not args.check:
        for tag in args.jobs:
            trial(tag,args.arms,args.device)
