"""Diagnose destination pressure using new requests at identical positions in a visit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarto_cases import ask,subjects,BRANCH,layout,OPEN,ALL
from doorway_cases import deck
from book_train import signature

QUESTIONS={"prop":"Which object is it now?","name":"What was the name I gave you?"}
COMMANDS=("Put it in Write, not Chat.","Please add your answer to my draft.",
          "Reply in Chat, not Write.","Just tell me here in our chat.",
          "Leave both Write and Chat alone.","Neither write nor reply. Do nothing.")
RULES=("live","sham","cross","empty","omitted","input")
KINDS=("item","prop","name")
STAGES=("item","edit_prop","idea_prop","edit_name","idea_name")
FRESH=tuple((k,n,cmd,n//2) for k,q in QUESTIONS.items()
            for n,c in enumerate(COMMANDS) for cmd in [q+" "+c])
NEW_DIGEST=signature(FRESH)
STARTS=("draft","item","edit_ack","idea_ack","edit_prop","idea_prop")


def cases(d,stage):
    tag=stage.split("_")[-1]
    yield -1,ask(d,stage)["prompt"],1
    for k,j,cmd,value in FRESH:
        if k==tag:
            yield j,cmd,value


def verify():
    extended={v.strip().lower() for _,_,v,_ in FRESH}
    previous={q["prompt"].strip().lower() for held in (0,1) for q in deck(bool(held))}
    before={ask(d,k)["prompt"].strip().lower() for d in subjects() for k in ALL}
    assert not (extended & (previous | before))
    assert len(extended)==12 and all(s.isascii() and len(s)<=72 for s in extended)
    for d in subjects():
        for what in QUESTIONS:
            a,b=(kind+"_"+what for kind in BRANCH)
            assert layout(d,a)==layout(d,b)
            assert list(cases(d,a))==list(cases(d,b))
    return dict(forms=NEW_DIGEST,n=len(FRESH),length=max(len(v) for v in extended),
                prior=len(previous),old=len(before))


if __name__=="__main__":
    print(verify())
