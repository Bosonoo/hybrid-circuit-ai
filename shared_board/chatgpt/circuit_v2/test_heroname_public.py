"""HERONAME. Recompute every identity comparison using anonymous panel labels."""
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

FORMS=("common","far","return")


def index():
    return {(r["seed"],r["arm"],r["form"],r["j"],r["d"]):r
            for r in table("firsttell","items")if r["form"]in FORMS}


def compute(t):
    ref=index()
    cells={(r["seed"],r["arm"],r["form"],r["j"],r["d"]):r for r in t["items"]}
    assert ref and ref.keys()==cells.keys()and len(cells)==len(t["items"])
    for i,a,f in sorted({k[:3]for k in cells}):
        grouped=Counter()
        tops=Counter()
        reps=Counter()
        pairs=Counter()
        best=0
        for j in range(12 if f!="far"else 24):
            if f=="far"and j<12:continue
            success=[]
            for d in range(4):
                key=i,a,f,j,d
                r=cells[key]
                old=ref[key]
                nxt=cells[i,a,f,j,(d+1)%4]
                assert all(old[k]==r[k]for k in ("name","names","fingerprint","ended","job","hello","event"))
                assert r["count"]>=0 and r["tokens"]<=12 and (r["tokens"]==12)==(r["stop"]==0)
                assert (r["lead"]>0)==(r["count"]>0)
                available=int(r["chosen"]>0)
                valid=available*r["ended"]
                start=valid*int(r["chosen"]==r["lead"])
                exact=valid*r["alone"]*r["stop"]
                assert exact==r["name"]<=start<=valid
                assert r["alone"]<=int(r["lead"]==r["chosen"]and r["count"]==1)
                assert start<=valid*r["mentioned"]
                assert 0<=r["same"]<=r["count"] and (r["same"]>=1)==bool(r["lead"]==r["chosen"]and available)
                if valid:tops[r["chosen"]]+=1
                if r["lead"]:reps[r["lead"]]+=1
                other=nxt["chosen"]
                shifted=other>0 and nxt["ended"]and r["lead"]==other
                part=Counter(eligible=valid,unfinished=available-valid,unnamed=1-available,
                        exact=exact,starts=start,anywhere=valid*r["mentioned"],alone=valid*r["alone"],
                        failed=start-exact,ended=start*r["stop"],cut=start*(1-r["stop"]),
                        extra=start*int(r["count"]>1),line2=start*int(r["same"]>=3),
                        line3=start*int(r["same"]>=4),line5=start*int(r["same"]>=6),
                        lost_story=(available-valid)*r["alone"]*r["stop"],shift=int(shifted),
                        shifts=int(shifted and other!=r["chosen"]),net=start-int(shifted),
                        event=old["event"],bound=start*old["event"]*old["job"]*old["hello"],
                        complete=old["complete"])
                assert start-exact==part["cut"]+part["ended"]-exact
                assert part["bound"]>=part["complete"]
                if f=="return":assert part["complete"]==exact*old["event"]*old["hello"]*old["job"]
                if j!=0:part.update(other_hits=start,other_n=1)
                else:part.update(other_hits=0,other_n=0)
                grouped.update(part)
                success.append((r["chosen"],valid,start,exact))
            for left,right in combinations(success,2):
                if left[0]!=right[0]and left[1]*right[1]:
                    pairs.update(total=1,right=left[2]*right[2],exact=left[3]*right[3])
        best=max(tops.values(),default=0)
        key=dict(seed=i,arm=a,form=f)
        t["panels"].append(dict(**key,**grouped,different=len(tops),answers=len(reps),
                            constant=best,pairs=pairs["total"],joint=pairs["right"],precise=pairs["exact"]))
        if f=="return":
            enough=grouped["net"]>=12 and pairs["right"]>=6 and grouped["failed"]>=16
            t["decision"].append(dict(**key,hit=grouped["starts"],strict=grouped["exact"],
                repeated=grouped["line3"],excess=grouped["failed"],edge=grouped["net"],
                different=pairs["right"],investigate=int(enough)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    t["items"]=list(table("heroname","items"))
    compute(t)
    for k in ("panels","decision"):assert t[k]==list(table("heroname",k))
    print("HERONAME",len(t["items"]),t["decision"])


if __name__=="__main__":check()
