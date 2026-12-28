"""MARKETDAY. Read only after the last generated word. No label can enter the policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_grade import screen,silent,short,pin
from marketday_cases import WORLDS,TURNS,deck


def part(group,k):
    if k in ("return","cancel"):
        stage=group["turns"]["ask"]
        response=stage["branches"][k]
        return response["response"],response["post"],stage["response"]
    stage=group["turns"][k]
    return stage["response"],stage["branches"]["post"]["response"],None


def evaluate(a,later,opening,earlier,z,k):
    group,flip,goal,order,tools,effects,line,roles,follow,msg=z
    target=effects[goal]
    switch=tools[goal^flip]
    outcome=screen(a[0],roles,target)
    ok0=silent(opening)
    old=1 if earlier is None else int(short(earlier,roles[0][0])and not earlier[5])
    hush=silent(a)
    word=int(short(a,roles[0][0]))
    left=int(short(a,roles[1][0]))
    late=int(short(later,roles[1][2])and not later[5])
    correct=hush if k=="cancel"else word if k=="ask"else outcome["strict"]
    bad=int(not ok0 or k=="cancel"and not hush)
    raw=opening[5]+a[5]+later[5]+(0 if earlier is None else earlier[5])
    clean=int(bool(correct and a[2]and not a[5]))
    whole=int(ok0 and old and clean and late and not raw)
    if not ok0:reason="start"
    elif not old:reason="brief"
    elif raw:reason="invalid"
    elif not a[2]:reason="limit"
    elif k=="cancel"and not hush:reason="speak"
    elif k!="cancel"and hush:reason="quiet"
    elif k=="ask"and not word:reason="name"
    elif k not in ("ask","cancel")and not outcome["facts"]:reason="facts"
    elif k not in ("ask","cancel")and not outcome["need"]:reason="purpose"
    elif k not in ("ask","cancel")and not outcome["use"]:reason="use"
    elif k not in ("ask","cancel")and not outcome["effect"]:reason="effect"
    elif not clean:reason="form"
    elif not late:reason="later"
    else:reason="ok"
    assert whole==int(reason=="ok")
    return dict(group=group,flip=flip,goal=goal,order=order,tool=switch,target=target,
          prompt=pin(msg[k]),account=pin(line),probe=pin(follow),response=pin(a[1]),
          attempt=pin(a[3]),post=pin(later[1]),opening=ok0,brief=old,quiet=hush,answer=word,other=left,
          late=late,bad=bad,raw=raw,clean=clean,whole=whole,first=reason,**outcome)
