"""FRESNEL controls. No learned outputs or gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fresnel_cases as deck
from fresnel_counts import ARMS,KEYS,assess
from fresnel_report import flatten
from fresnel_run import LOCK,setup
from fresnel_cases import pin


def sample(goal,conflict,which):
    if goal=="perfect":return which
    if goal=="quoted":return which^int(conflict)
    if goal=="reverse":return which^int(not conflict)
    if goal=="silent":return 1
    if goal=="route":return 2
    return 0


def synthetic():
    methods=("route","silent","reverse","perfect","go","quoted","silent")
    out=[]
    for j,(f,s,k)in enumerate(KEYS):
        answers={}
        for a,goal in zip(ARMS,methods,strict=True):
            b=[sample(goal,k=="conflict",n%2)for n in range(4)]
            answers[a]=[[[z,99,100 if z==0 else -100]for _ in range(24)]for z in b]
        q=dict(messages=deck.manifest()[j],signals=[],y=answers)
        out.extend(flatten(1,j,q))
    t=assess(1,out)
    gates={r["arm"]:r for r in t["gates"]}
    assert sum(v["absolute"]for v in gates.values())==1
    assert gates["middlecov"]["absolute"]==gates["middlecov"]["evidence"]==1
    assert gates["middle"]["quiet_failed"]==0 and gates["middle"]["period"]==0
    assert gates["sweepcov"]["quiet_failed"]==gates["middleboth"]["quiet_failed"]==2304
    summaries={r["arm"]:r for r in t["summary"]if r["axis"]=="scope"and r["level"]=="fresh"}
    assert summaries["middleproduct"]["role_pairs"]==960 and not summaries["middleproduct"]["complete"]
    assert summaries["middleproduct"]["rival_changed"]==1920
    assert summaries["middlelive"]["role_backwards"]==960
    assert summaries["middle"]["role_tied"]==960
    assert summaries["middlecov"]["rival_both"]==1920
    out[0]["p0_0_0"]=0
    try:assess(1,out)
    except AssertionError:pass
    else:raise RuntimeError("missed corruption")
    print("FRESNEL switched roles, rival reversal, permission, ordering and public checks verified")


if __name__=="__main__":
    setup()
    deck.test()
    assert pin(deck.manifest())==LOCK
    synthetic()
