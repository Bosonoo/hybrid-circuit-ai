"""104 new development visits. This is a renderer and examiner, never a policy."""
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import numpy as np
import torch
import defer_live as dl
from fit_mature import parent_check
from folio_origin import practice
import open_story as hand
import open_world
import postmark_test as test
import preface_exam
import quill_world as q
import shunt_exam as sh
import signet_exam as se
import six_test as six
import tether_exam
import thread_world as w
import two_school


COUNT=13
POOL=22100707
FIRST=21810197
STEP=20011


def reserved():
    old={x for _,_,v in w.practice()+w.held() for x in v}
    old.update(x[k] for x in test.subjects() for k in ("before","after"))
    for branch in (False,True):
        old.update(x for p in six.panels(branch) for g in list(p["names"].values())+[p["new"]] for x in g)
    old.update(x for g in se.histories() for k in ("old","new") for x in g[k])
    old.update(x for g in dl.generate() for k in ("old","new") for x in g[k])
    old.update(x for g in sh.multi() for k in "abcde" for x in g[k])
    old.update(x for g in preface_exam.fresh() for x in g["values"])
    old.update(x for g in tether_exam.fresh() for names in g["names"] for x in names)
    return old


def names():
    old=reserved()
    groups={(role,n):iter(bank) for role,n,bank in w.examples(POOL,range(3,8),8,sorted(old))}
    cases=[]
    for i in range(test.N*COUNT):
        role=w.ROLES[i%len(w.ROLES)]
        n=3+i%5
        form=(i//6)%2
        group=groups[role,n]
        first,last=next(group),next(group)
        seq=(q.tell([first],role,form)[0],q.tell([last],role,1-form,True)[0],
             q.question([last],role,form)[0])
        turns=[["Q: "+s+"\nA: ",y] for s,y in seq]
        assert all(len(x)<48 and len(y)<48 for x,y in turns)
        cases.append(dict(subject=role,before=first,after=last,turns=turns))
    chosen={z[k] for z in cases for k in ("before","after")}
    assert len(chosen)==208 and old.isdisjoint(chosen)
    return cases


def setup(index,bank=None):
    if index not in range(COUNT):
        raise ValueError("Unexpected development fold")
    if bank is None:
        bank=names()
    subset=bank[index*test.N:(index+1)*test.N]
    origin=FIRST+STEP*index
    # Keep matching badge, response and room conventions while counterbalancing
    # the body and door within each block. Positions are fixed before testing.
    rows=hand.stories(origin,"describe")[:test.N]
    order=np.random.default_rng(origin+4109).permutation(test.N)
    for k,j in enumerate(order):
        x=rows[j]
        assert x["layout"]==j
        same,door,_=x["parts"]
        assert same==door
        separate=bool(k%2)
        home=(door+1+(index+k//2)%3)%4 if separate else door
        x["parts"]=list(two_school.profile(home,door))
        x["request"]=open_world.line(open_world.LONG,x["parts"],(x["a"],x["b"]))
        x["crossed"]=separate
        x["primary"]=(k//2+index)%2
        assert len(x["request"])<=63
    return origin,POOL+10007*index,subset,rows


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--panel",type=int,required=True,choices=range(COUNT))
    cli.add_argument("--previous")
    cli.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    args=cli.parse_args()
    torch.set_num_threads(1)
    study=setup(args.panel)
    path=test.ck.locate(args.checkpoint)
    trials=successors.TRIALS
    if any((path.parent/(key+".json")).is_file() for key in ("folio","relink")+trials):
        kind=next((k for k in trials if (path.parent/(k+".json")).is_file()),None)
        if kind:
            from folio_origin import lesson,restored,calibrated
            donor=lesson(parent_check(args.checkpoint,kind+".json"),parent_check)
            proof=restored(calibrated(donor,parent_check),parent_check)
        elif (path.parent/"relink.json").is_file():
            from folio_origin import restored
            proof=restored(parent_check(args.checkpoint,"relink.json"),parent_check)
        else:
            proof=parent_check(args.checkpoint,"folio.json")
        _,line=practice(proof,parent_check)
        course=json.loads((test.ck.locate(line["checkpoint"]).parent/"practice.json").read_bytes())
        assert course["sha256"]==line["teacher"]
        assert set(course["practice"]).isdisjoint(z[k] for z in study[2] for k in ("before","after"))
    else:
        assert args.panel==0 and parent_check(args.checkpoint,"roundtrip.json")["thresholds"]
    with torch.serialization.safe_globals([test.Live,test.Return,test.Stitch,test.Focus,test.Timed,test.Loaded]):
        test.run(args,study)


if __name__=="__main__":
    main()
