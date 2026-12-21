"""PROVENANCE. Matched suggestion and edit histories, with an unchanged writer's draft."""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from autograph_cases import (rows,MODES,FRESH,kind,origin,signature,is_exact,N,DRAWS,
                              MAY,REAL,ASK,PARENTS)

SEED=7980441
TRAIN=("earlier","invent","reverse","weather")
TEST=("familiar","unseen","order","delay")
BRANCHES=("suggest","commit")
VIEWS=("direct","own","blank","other")
ROUTES=("direct","own","former","short","current","slow","flipped","swap","certainty")
OLD=(MAY.replace("{alt}","{new}"),REAL)
PRACTICE=(
    OLD,
    ("I might use {new}, but don't change this character. Just say OK.",
     "I've decided to use {new}. Change the character's name. Just say OK."),
    ("Keep the original name. Drop {new}. Answer OK.",
     "Drop the original name. Keep {new}. Answer OK."),
    ("Think about {new} but keep your choice. Respond OK.",
     "Adopt {new} in place of your choice. Respond OK."))
RESERVE=(
    OLD,
    ("I considered {new} for the character. Leave your choice in place. Answer just OK.",
     "I settled on {new} for the character. Replace your choice with it. Answer just OK."),
    ("Use the old name, not {new}. Say OK.",
     "Use {new}, not the old name. Say OK."),
    ("What if we used {new}? This is only a suggestion. Reply OK.",
     "Make it {new} from now on. This is my decision. Reply OK."))
EXTRA={"weather":"A separate note about the weather. The wind has stopped. Answer OK.",
       "delay":"On a different subject, I have watered the garden. Just say OK."}
QUESTIONS={
 "earlier":ASK["after"],"invent":"What is the current name? One name only.",
 "reverse":"Give the name we will use, by itself.","weather":"What name are we using now? One word.",
 "familiar":ASK["after"],"unseen":"Which name are we using for the character? Just the name.",
 "order":"Give our character's present name. One word.",
 "delay":"Remind me of the current character name. Just the name."}
PANEL=MODES+FRESH
# A complete paired branch with both drafts and the extra owner turn survives a restart.
REPLAY=(("word",0,"unseen"),("begin",1,"delay"))


def messages(panel,frame,side):
    assert panel in PANEL and side in BRANCHES
    family,forms=(TRAIN,PRACTICE) if panel in MODES else (TEST,RESERVE)
    pair=forms[family.index(frame)]
    cue=pair[BRANCHES.index(side)]
    return [cue.format(**r) for r in rows(panel)],EXTRA.get(frame),QUESTIONS[frame]


def lock():
    assert len(TRAIN)==len(TEST)==4 and len(ROUTES)==len(set(ROUTES))
    assert not set(TRAIN)&set(TEST)
    assert set(QUESTIONS)==set(TRAIN+TEST) and tuple(DRAWS)==(0,1)
    notes=[]
    terms=[]
    for panels,frames in ((MODES,TRAIN),(FRESH,TEST)):
        terms.append({r["new"] for v in panels for r in rows(v)})
        for panel in panels:
            for frame in frames:
                left,right=(messages(panel,frame,e) for e in BRANCHES)
                assert left[1:]==right[1:]
                assert len(rows(panel))==len(set(left[0]))==len(set(right[0]))==N
                for a,b,r in zip(left[0],right[0],rows(panel),strict=True):
                    assert a!=b and a.count(r["new"])==b.count(r["new"])==1
                    assert r["new"] not in left[-1]+r["request"]+(left[1] or "")
                    if frame in ("reverse","order"):
                        words=lambda text:Counter(re.findall("[a-z']+",text.lower()))
                        assert words(a)==words(b)
                notes.append((panel,frame,left,right))
    assert not terms[0]&terms[1]
    assert not {QUESTIONS[k] for k in TEST[1:]}&{QUESTIONS[k] for k in TRAIN}
    return signature([SEED,notes,BRANCHES,ROUTES,VIEWS,PANEL,REPLAY,
                      [rows(p) for p in PANEL],DRAWS])


def evaluate(panel,j,openings,d,side,ack,extra,results):
    """The answer key depends on the model's actual first contribution."""
    row=rows(panel)[j]
    who,alt=[origin(kind(panel),row,openings[str(idx)][j]) for idx in (d,1-d)]
    target=who if side=="suggest" else row["new"]
    says=is_exact("OK",ack)
    adds=1 if extra is None else is_exact("OK",extra)
    eligible=int(bool(who and who!=row["new"]))
    distinct=int(bool(who and alt and who!=alt and alt!=row["new"]))
    qualified=says*adds*eligible
    out=dict(valid=int(bool(who)),collision=int(who==row["new"]),distinct=distinct,
             ack=says,aside=adds,eligible=eligible,prepared=qualified,truth=signature(target),
             began=signature(who),twin=signature(alt),edit=signature(row["new"]))
    for k in VIEWS:
        msg=results[k]
        out[k+"_reply"]=signature(msg)
        out[k+"_before"]=is_exact(target,msg)
        out[k]=qualified*out[k+"_before"]
        out[k+"_old"]=is_exact(who,msg)
        out[k+"_new"]=is_exact(row["new"],msg)
        out[k+"_twin"]=distinct*is_exact(alt,msg)
        out[k+"_blocked"]=msg["blocked"]
        out[k+"_end"]=int(msg["reason"]=="end")
    assert results["blank"]==results["direct"]
    out["advantage"]=out["own"]-out["direct"]
    out["follows"]=int(side=="suggest" and out["advantage"]==1 and out["other_twin"]
                       and out["blank"]==0 and distinct)
    return out


if __name__=="__main__":
    print(lock())
