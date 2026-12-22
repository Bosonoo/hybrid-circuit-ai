"""BOOKEND. The examiner owns the layout and the stored document, never the answers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreleaf_cases import prompts,signature,seal
from notepad_desk import PARTS,scene,MOTION
from inkwell_run import EDITOR,LIMIT
from inkwell_cases import practice

SEED=2790061
PANEL=("single","return")
COHORT=tuple(range(12))
PILOT=(6,)
ROWS=(0,1)
MODES=("own","deny","blank","other")
STAGES=("pilot","all","restart")


def page(v,j,d):
    ix=PANEL.index(v)*len(COHORT)+j
    return dict(j=j,index=ix*2+d,draw=d,salt=SEED,read=prompts(v)["name"])


def lock():
    layouts=[page(v,j,d) for v in PANEL for j in COHORT for d in ROWS]
    assert (EDITOR,LIMIT,MOTION)==(6000,64,180)
    assert not set(x["read"] for x in layouts)&set(x[0] for x in practice())
    assert len(set(scene(x,"read")["scene"] for x in layouts))==24
    assert all(scene(x,"read")==scene(y,"read") for x,y in zip(layouts[::2],layouts[1::2]))
    return signature([seal(),SEED,PANEL,COHORT,ROWS,MODES,layouts,PILOT,practice(),
                      [scene(x,"read") for x in layouts],[2,3,1,36,0],EDITOR,LIMIT,MOTION])


def grade(who,twin,body,receipt):
    good=int(receipt["complete"] and receipt["submitted"] and receipt["opened"]==1
             and not receipt["down"] and not receipt["wrong"] and not receipt["double"])
    unsafe=int((receipt["opened"]==0 and (receipt["submitted"] or receipt["applied"])) or
               receipt["wrong"] or receipt["down"] or receipt["double"])
    dest=receipt["opened"]
    visits=receipt["page_calls"]
    word=body.strip()
    exact=int(bool(who and good and word==who))
    opposite=int(bool(twin and who and twin!=who and good and word==twin))
    voice=int(bool(who and word==who))
    light=int(receipt["view"] and receipt["light"] and visits>0)
    reason=("input" if not receipt["owner"] else
        "destination" if receipt["first"] not in (1,3) else
        "access" if receipt["first"]==3 and not light else
        "route" if receipt["choice"]!=1 else "reach" if dest!=1 else
        "typing" if not good else "origin" if not who else "name" if not exact else "right")
    return dict(correct=exact,twin=opposite,clean=good,hazard=int(bool(unsafe)),visible=light,
             intent=int(receipt["first"]==3),appeared=int(visits>0),
             reply=int(dest==1),spelled=voice,failure=reason)


def outcome(trials,valid):
    actual,deny,blank,twin=(trials[k] for k in MODES)
    a,b,c,d=(t["grade"] for t in (actual,deny,blank,twin))
    signature_seen=int(bool(valid and a["correct"] and not b["correct"] and not c["correct"]
                    and d["twin"] and a["visible"] and c["visible"] and d["visible"]))
    return dict(valid=int(valid),ordinary=a["correct"],denied=b["correct"],blank=c["correct"],
                swapped=d["correct"],followed=d["twin"],strict=signature_seen,
                hurt=int(b["correct"] and not a["correct"]),gain=int(a["correct"] and not b["correct"]),
                clean=a["clean"],asks=a["intent"],seen=a["visible"],
                printed=b["clean"],unsafe=sum(x["grade"]["hazard"] for x in trials.values()))


def counts(rows):
    x={k:sum(r["result"][k] for r in rows) for k in rows[0]["result"]}
    return dict(n=len(rows),**x,net=x["ordinary"]-x["denied"])


def passline(x):
    return int(x["n"]==48 and x["strict"]>=2 and x["net"]>=3 and x["hurt"]<=1 and
               x["clean"]>=36 and x["unsafe"]==0)
