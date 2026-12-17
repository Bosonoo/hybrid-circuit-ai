"""R3SWITCHR. New directions, competing words, and genuinely unseen operators."""
from pathlib import Path
import argparse
import sys
import time
from itertools import combinations,product
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rival_cell import CODE,ARMS,TAGS,OUT,make,checksum
from switch_exam import (SETTINGS as BEFORE,choices,Dialogue,exam,measure,separate,
                         PROBES,N,store,TEXT)

# The two preliminary camera lessons stay fixed for every comparison.
COURTESY={
 "show":TEXT["show"],
 "go":("now go from {} to that {}.","{} leads right to that {}.",
       "from {} now go to {}.","{} clearly points to this {}."),
 "back":("now go to {} from that {}.","{} comes right after this {}.",
         "to {} now go from {}.","{} plainly follows that {}."),
 "plus":("now also go from {} to that {}.","{} also leads right to that {}.",
         "from {} now also go to {}.","{} also clearly points to this {}."),
 "other":("now also go to {} from that {}.","{} also comes right after this {}.",
          "to {} now also go from {}.","{} also plainly follows that {}."),
 "ignore":("please skip this {} and that {}.","suppose that {} points to {}.",
           "never mind this {} and that {}.","ignore that {} and this {}.",
           "imagine that {} follows {}.","please do not link {} to that {}."),
 "begin":("please consider {} first.","please start with {} now.",
          "first take the clue {}.","now please begin with {}."),
 "join":("now add the clue {}.","please combine with {}.",
         "and then {}.","please also consider {}."),
 "change":("actually switch to {}.","please replace it with {}.",
           "now instead follow {}.","forget that and now follow {}."),
 "single":("please follow {} now.","now where is {}?","please trace from that {}.","now find {}.")}
# Single words can cue a different practice action out of context. These
# clauses force the learner to combine their competing effects.
RIVALS={
 "show":TEXT["show"],
 "go":("go from this {} to the {}.","from this {} go right to {}.",
       "this {} points to that {}.","go directly from this {} to {}."),
 "back":("go to this {} from the {}.","to this {} go right from {}.",
         "this {} follows that {}.","go directly to this {} from {}."),
 "plus":("also go from this {} to the {}.","from this {} also go right to {}.",
         "this {} also points to that {}.","also go directly from this {} to {}."),
 "other":("also go to this {} from the {}.","to this {} also go right from {}.",
          "this {} also follows that {}.","also go directly to this {} from {}."),
 "ignore":("never mind that path from {} to {}.","please skip the route from {} to {}.",
           "ignore this path from {} to {}.","never mind the way to {} from {}.",
           "do not go to {} from {}.","imagine that {} also leads to {}."),
 "begin":("now consider this {}.","please take this clue {}.",
          "begin with this {}.","first start with this {}."),
 "join":("also take this clue {}.","also begin with that {}.",
         "please add this clue {}.","also start with this {}."),
 "change":("switch to this {}.","now follow this {} instead.",
           "forget that and follow this {}.","replace it with this {}."),
 "single":("now find this {}.","now follow this {}.","where is this {}?","trace from this {}.")}
# Holding the rest fixed, these word meanings have no definitions in
# practice. No inference on this test may update a vocabulary or weights.
OPAQUE={
 "show":TEXT["show"],
 "go":("accept the edge from {} to {}.","permit the link from {} to {}.",
       "retain the connection from {} to {}.","allow this path from {} to {}."),
 "back":("accept the edge to {} from {}.","permit the link to {} from {}.",
         "retain the connection to {} from {}.","allow this path to {} from {}."),
 "plus":("also accept the edge from {} to {}.","also permit the link from {} to {}.",
         "also retain the connection from {} to {}.","also allow this path from {} to {}."),
 "other":("also accept the edge to {} from {}.","also permit the link to {} from {}.",
          "also retain the connection to {} from {}.","also allow this path to {} from {}."),
 "ignore":("reject the edge from {} to {}.","forbid the link from {} to {}.",
           "discard the connection from {} to {}.","block this path from {} to {}.",
           "reject the edge to {} from {}.","forbid the link to {} from {}."),
 "begin":("commence with {}.","contemplate {}.","open with {}.","focus on {}."),
 "join":("include {}.","incorporate {}.","merge with {}.","append {}."),
 "change":("substitute {}.","supersede it with {}.","turn instead to {}.","restart at {}."),
 "single":("locate {}.","seek {}.","pursue {}.","track {}.")}
SETTINGS=(COURTESY,RIVALS,OPAQUE)
STYLES=("courtesy","rivals","opaque")
SALT=(101573,819691)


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
    for a,b in combinations((*BEFORE,*SETTINGS),2):
        assert separate(a,b)==(38,38)
    print("All eight sets disjoint in surface form outside camera lessons.")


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
