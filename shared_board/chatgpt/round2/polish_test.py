"""Repeat the W1 tests and add entirely fresh conversation panels."""
import sys
import argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,words
from project_test import score,check,stories,NEW,N
from project_words import SET,IF,ASK,GO,CHANGE
from polish import precise
from polish_words import forms
from train import setup

DESC = ("I want to include a {a}.","A {a} would be nice.","We should add a {a}.",
        "Let's have a {a} in there.","Please use a {a} too.","For this drawing, put in a {a}.")
WHEN = ("If you chose a {a}, use a {b} instead.","If it includes a {a}, please add a {b}.",
        "If there's a {a}, I want a {b}.","If we put a {a} in the picture, add the {b}.",
        "If we already have a {a}, switch to a {b}.","If it has a {a}, put in a {b} please.")
QUESTION = ("What do we plan to draw?","What's in the drawing so far?",
            "Can you tell me what we're about to draw?","Which three things have we got?",
            "Say what the plan is.","What are the things you plan to draw?")
PLEASE = ("Now please paint it for me.","Sketch what we agreed on.","Draw the whole picture now.",
          "Draw the picture we planned.","Will you draw it for me?","Make that picture please.")
FURTHER = DESC,WHEN,QUESTION,PLEASE
SALT = 916214


def validate(p):
    check(p)
    def closed(pattern):
        return tuple(z.casefold() for z in words(pattern.format(a="house",b="windmill")))
    training = {closed(t):t for group in forms() for t in group}
    for group in (NEW,FURTHER):
        test = {closed(t):t for g in group for t in g}
        assert not test.keys()&training.keys(),[test[k] for k in test.keys()&training.keys()]
    assert not {closed(t) for g in NEW for t in g}&{closed(t) for g in FURTHER for t in g}
    for seed in (1,2,3):
        for key in "DCNL":
            x,h,p0,u = stories(key,seed,p,SALT,FURTHER)
            assert len(h)==(N if key=="D" else 2*N)
            assert all(len(words(v))<=16 for lines in h for v in lines)
            assert (x.sum(1)%4==0).all()
            if key!="D":
                assert (p0[:N]==p0[N:]).all() and ((u[:N]!=u[N:]).sum(1)==1).all()
                assert all(a[3:]==b[3:] for a,b in zip(h[:N],h[N:]))
    print("New wording and fresh splits checked.")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--stage",default="all")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{n}.json") for n in ("practice","panels")]
    if args.stage=="check":
        validate(p)
    else:
        for name in args.runs:
            for stage in (["sessions","fresh","pictures","retention"] if args.stage=="all" else [args.stage]):
                if stage=="fresh":
                    score(name,d,p,"sessions",args.device,"W1Rf",precise,salt=SALT,forms=FURTHER)
                else:
                    score(name,d,p,stage,args.device,"W1R",precise)
