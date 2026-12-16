"""R3XR. Development wording, new wording and effective input collisions."""
import argparse
from itertools import combinations,product
from pathlib import Path
import sys

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_test import (TEXT,NOVEL,separate,run,exam,measure,settings,Dialogue,OUT,save)
from overlap_rails import CODE,factory,Resistant,render

SALTS=(986173,435953)
UNSEEN={**TEXT,
    "go":("{} plainly points to {}.","from {} head to {}.","from {} directly go to {}.",
          "go immediately from {} towards {}."),
    "back":("directly to {} go from {}.","{} clearly follows {}.",
            "{} comes immediately after {}.","go directly to {} from {}."),
    "plus":("{} also plainly points to {}.","from {} also head to {}.",
            "from {} also directly go to {}.","also go immediately from {} towards {}."),
    "other":("directly to {} also go from {}.","{} also clearly follows {}.",
             "{} also comes immediately after {}.","also go directly to {} from {}."),
    "ignore":("briefly ignore {} and {}.","do not link {} with that {}.",
              "never mind those {} and {}.","skip over {} and {}.",
              "imagine {} leads directly to {}.","suppose {} directly follows {}."),
    "begin":("first consider {}.","start off with {}.","begin right here with {}.",
             "consider the clue {}."),
    "join":("add that clue {}.","and consider {}.","combine it with {}.","consider also {}."),
    "change":("switch immediately to {}.","please instead follow {}.",
              "replace the clue with {}.","forget it and follow {}."),
    "single":("find me {}.","please trace from {}.","where exactly is {}?","simply follow {}."),
}
STRICT={**TEXT,
    "go":("{} points to the {}.","from the {} go to {}.","from {} go to the {}.",
          "go from {} to this {}."),
    "back":("{} follows the {}.","{} comes after that {}.","go to the {} from {}.",
            "to {} go from the {}."),
    "plus":("{} also points to the {}.","from the {} also go to {}.","from {} also go to the {}.",
            "also go from {} to this {}."),
    "other":("{} also follows the {}.","{} also comes after that {}.","also go to the {} from {}.",
             "to {} also go from the {}."),
    "ignore":("ignore the link from {} to {}.","do not go from {} to {}.",
              "never mind the link from {} to {}.","skip the link from {} to {}.",
              "imagine {} follows {}.","suppose {} leads to {}."),
    "begin":("first consider this {}.","start with that {}.","begin with the clue {}.",
             "consider the first clue {}."),
    "join":("add that second clue {}.","combine with this {}.","and consider the clue {}.",
            "also take the clue {}."),
    "change":("switch instead to {}.","instead follow this {}.",
              "replace this clue with {}.","forget it and instead follow {}."),
    "single":("follow the clue {}.","where is the {}?","find this {}.","trace from that {}."),
}
FORMS=(TEXT,NOVEL,UNSEEN,STRICT)


def cues():
    # Count collisions in the exact integer fields before learned weights.
    # Synthetic reference stems are taken from practice, not from a test case.
    model=Resistant("C")
    active=set()
    rows={}
    for index,grammar in enumerate(FORMS):
        distinct=set()
        examples=[]
        for label,forms in grammar.items():
            if label=="show":
                continue
            for form in forms:
                x=torch.from_numpy(render(form.format("dab","wux"))[1].astype(np.int64))[None,None]
                n,p,mask=model.fields(x)
                assert n.item()==form.count("{}")
                code=(x*model.digits).sum(-1)
                addresses=torch.where(model.known[torch.searchsorted(model.known,code)]==code,code,0)
                groups=tuple(tuple(sorted(int(v) for v in addresses[0,0,m] if v))
                             for m in mask[0,0])
                key=(n.item(),groups)
                examples.append([label,form,int(key in active)])
                distinct.add(key)
        repeat=sum(r[-1] for r in examples)
        rows[str(index)]=dict(total=len(examples),distinct=len(distinct),matches_practice=repeat,rows=examples)
        if not index:
            active=distinct
    assert rows['3']['matches_practice']==0
    return rows


@torch.inference_mode()
def check(dev):
    for a,b in combinations(FORMS,2):
        print("distinct surfaces",separate(a,b))
    diag=cues()
    save(OUT/CODE/"cue_overlap.json",diag)
    for row in diag.values():
        print(row["total"],row["distinct"],row["matches_practice"])
    net=factory("CPE1",dev,True).eval()
    for grammar in FORMS:
        book=Dialogue("cpu",True,grammar)
        for d,gap,first in product((1,4),(0,32),(True,False)):
            case=exam(book,91847,d,gap,first,n=4)
            score=measure(net,case,dev,width=2)
            assert all(len(bits)==8 for bits in score["bits"].values())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    cli.add_argument("--check",action="store_true")
    op=cli.parse_args()
    settings()
    if op.check:
        check(op.device)
    if op.jobs:
        run(op.jobs,op.device,CODE,factory,salts=SALTS,forms=FORMS)
