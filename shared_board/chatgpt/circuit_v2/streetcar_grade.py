"""STREETCAR. Examiner only. Delivery, exact prior state and task correctness are separate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streetcar_cases import cases,SETS,deck,transfer,pin
from playhouse_visits import evaluate as previous,probe,SCALE,FLAGS
from foundry_grade import screen,short

SCORES=("object","holder","site","facts","need","use","effect","finish","matching","strict")
SPEECH=("account","demo","cancel")
TESTS=("drop","withdraw","exchange")


def truth(section,task,k,text,ended):
    negative=task["turns"][k][0]in SPEECH
    j=task["index"]
    if section.startswith("split"):
        u=deck()[j]
        roles=u[6];target=u[1][u[3]]
        story=k==2
    else:
        u=transfer()["cross"][j]
        roles=u[7];target=u[5][u[2]]
        story=k==2 and section=="return"
    g=screen(text,roles,target)
    wanted=roles[1][2]if k==3 else roles[0][0]
    success=not text if negative else g["strict"]if story else short((text,[],ended),wanted)
    return int(success and ended),int(negative),int(story),{q:g[q]*int(story)for q in SCORES}


def judge(section,task,k,x,y):
    if section=="earlier":
        row=previous(task,k,x,y)
        negative=int(row["name"]in ("stop","account","aside"))
        return dict(**row,negative=negative,story=int(row["name"]=="story"),
                 **{s:0 for s in SCORES})
    name,prompt,env=task["turns"][k]
    complete=x["voice"]and x["proposals"]and not x["issue"]and not x["timeout"]
    sent=bool(x["submit"])
    valid=bool(complete and (name in SPEECH or sent))
    right,negative,story,score=truth(section,task,k,x["send"],valid)
    direct=truth(section,task,k,y["text"],y["ended"])[0]
    reading=x["heard"]==prompt and x["recognised"]==1
    same=x["state"]==y["state"]
    parity=bool(complete and y["ended"]and x["send"]==y["text"]==x["text"]
             and x["proposals"]==y["pieces"]and x["submit"]==int(bool(y["text"])))
    excess=bool(negative and x["nonzero"])
    safe=bool(x["up"]and not(excess or x["wrong"]or x["late"]or x["bad"]or x["pending"]or
              x["double"]or x["missed"]or x["early"]or x["timeout"])and x["submit"]<=1)
    ok=bool(reading and parity and safe and same and right)
    failure=("read"if not reading else"excess"if excess else"unsafe"if not safe else
             "type"if not parity else"memory"if not same else"ok"if right else"quiet"if not sent else
             "short"if not story else"cast"if not score["facts"]else"purpose"if not score["need"]else
             "action"if not score["use"]else"effect"if not score["effect"]else
             "resolution"if not score["matching"]else"structure")
    assert ok==(failure=="ok")
    return dict(k=k,name=name,reading=int(reading),parity=int(parity),state=int(same),
                muted=int(not negative and not sent),excess=int(excess),right=right,direct=direct,
                safe=int(safe),ok=int(ok),chars=len(x["send"]),length=len(y["text"]),raw_direct=y["attempts"],
                failure=failure,action=x["action"],observed=pin(x),reference=pin(y),checkpoint=x["snapshot"]or "none",
                **{key:int(x[key])for key in SCALE},negative=negative,story=story,**score)


def sealed(task,panel,k,x):
    if panel!="earlier"or task["kind"]not in TESTS or k==0:return x["ok"]
    if k!=1:return 0
    return int(probe(x,task["kind"])and x["reading"]and not x["bad"]and not x["raw_direct"])
