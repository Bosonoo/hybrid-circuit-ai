"""WORKLIGHT. Simulated perfect decisions and failures in an opposing response, stop and release."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worklight_counts as c


def fixture():
    c.audit()
    sample=[]
    for j,(a,scene,side,b,*_)in enumerate(c.deck()):
        silent=b=="cancel"
        seen=int(a=="working"and b.startswith("new"))
        sample.append(dict(seed=1,j=j,scene=scene,arm=a,branch=b,side=side,case=c.pin(c.deck()[j]),
             ready=1,open_bad=0,ended=1,blocked=0,next_bad=0,pieces=1 if silent else 36,quiet=int(silent),
             view="absent"if silent else "x",card=int(not silent),later=1,story="a",
             practice=0,act_copy=0,every=0,facts=1,actor=1,object=1,place=1,overlap=seen,match=seen))
    return sample


def test():
    data=fixture()
    yes=[dict(**dict.fromkeys(c.BITS,1),mechanism="answer")]
    assert all(x["passed"]for x in c.score(1,data,yes)["gate"])
    sample=next(v for v in data if v["arm"]=="owner"and v["branch"]=="new1")
    sample["next_bad"]=1
    sample["later"]=0
    result=c.score(1,data,yes)
    assert [x["passed"]for x in result["gate"]]==[1,1,0,1]
    z,=[r for r in result["summary"]if r["arm"]=="owner"and r["panel"]=="new"]
    assert z["goal_whole"]==z["tool_whole"]==7 and z["complete"]==16 and z["whole"]==15
    for r in result["changes"]:
        if r["key"]=="whole"and r["panel"]=="new":
            assert r["fixed"]==int(r["before"]=="owner") and r["spoiled"]==int(r["after"]=="owner")
    data[0]["ended"]=0
    data[-1]["quiet"]=0
    result=c.score(1,data,yes)
    assert not result["graded"][0]["whole"]and not result["gate"][-1]["clean"]
    assert not result["graded"][-1]["complete"]
    for v in yes:v["resolves"]=0
    assert not any(x["passed"]for x in c.score(1,data,yes)["gate"])
    print("WORKLIGHT",c.audit(),"reversals, cancellation and late errors")


if __name__=="__main__":test()
