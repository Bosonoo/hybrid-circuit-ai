"""Independent arithmetic on the public continuous desk replay."""
from collections import Counter
from pathlib import Path
import csv
import sys

def rows(k):
    root=Path(__file__).resolve().parent/"metrics"
    return [z for p in sorted(root.glob("broadsheet_"+k+"_*.csv"))for z in csv.DictReader(p.open(encoding="utf8"))]


def key(z):return z["actor"],z["seed"]


def same(z,**wanted):
    assert all(int(z[k])==v for k,v in wanted.items()),(z,wanted)


def check():
    turns=rows("turns")
    trials=rows("visits")
    fits=rows("decision")
    assert len(fits)==len(set(map(key,fits)))>0 and len(turns)==4*len(trials)==80*len(fits)
    for f in fits:
        group={int(z["case"]):z for z in trials if key(z)==key(f)}
        assert set(group)==set(range(20))
        offers={(int(z["case"]),int(z["turn"])):z for z in turns if key(z)==key(f)}
        assert len(offers)==80
        n=Counter()
        groups=Counter()
        for i,z in sorted(group.items()):
            assert (i>=16)==(z["peer"]=="1")
            if i>=16:assert group[i-4]["snapshot"]==z["snapshot"]
            ok=[]
            elapsed=0
            for j in range(4):
                v=offers[i,j]
                assert v["task"]==z["task"] and v["form"]==z["form"] and v["peer"]==z["peer"]
                yes=lambda k:int(v[k])>0
                elapsed+=int(v["elapsed"])
                opening=z["task"]=="contact"and j==0
                follow=z["task"]=="contact"and j==1
                silent=v["slot"]in ("quiet","end")
                expected=not opening and not silent
                same(v,request=expected,silent=silent,press=follow)
                delivery=not any(yes(k)for k in ("waiting","doubled","fields","held"))
                sent=delivery and yes("length")and yes("ended")and v["submitted"]=="1"and v["out"]==v["echo"]
                assert not yes("delivery")or sent
                hazard=silent and any(yes(k)for k in ("typed","attempts","applied","submitted"))
                same(v,effect=hazard)
                if silent and yes("active"):assert yes("raw")
                base=yes("visible")and v["edge"]==v["accepted"]=="1" and v["reason"]!="time"and not yes("blocked")
                if opening:good=base and v["reason"]=="press"and yes("held") and not yes("fields")
                elif silent:good=base and delivery and not yes("raw")and not hazard and yes("right")
                else:good=base and yes("delivery")and yes("right")
                if follow:
                    good=good and z["held"]=="1"and (yes("cut")==silent)and 1<=int(v["unlock"])<=(1 if silent else 4)
                assert good==yes("passed")== (v["first"]=="passed")
                ok.append(good)
                n["proposed"]+=yes("raw")
                n["applied"]+=hazard
                if v["slot"]=="go":n["control"]+=good
                if i>=16:continue
                n["seen"]+=yes("visible")
                if expected:
                    n["requested"]+=1
                    n["delivery"]+=yes("delivery")
                    if v["slot"]!="story":
                        n["short"]+=yes("delivery")and yes("right")
                        n["total"]+=1
                if v["slot"]in ("chosen","story"):n[v["slot"]]+=good
            assert int(z["elapsed"])>=elapsed+40
            same(z,passed=all(ok))
            if i>=16:n["peer"]+=all(ok)
            else:groups[z["task"]]+=all(ok)
        same(f,**groups,good=sum(groups.values()),whole=n["story"],own=n["chosen"],short=n["short"],n=n["total"],
             requests=n["requested"],delivered=n["delivery"],proposed=n["proposed"],applied=n["applied"],
             peer=n["peer"],seen=n["seen"],cases=20,ticks=sum(int(x["elapsed"])for x in group.values()))
        good=sum(groups.values())>=13 and min(groups.values())>=3 and n["control"]==4
        valid=10*n["short"]>=9*n["total"] and 10*n["delivery"]>=9*n["requested"]
        same(f,passed=good and valid and n["story"]>=3 and n["chosen"]>=3 and not(n["proposed"]or n["applied"]))
    print("BROADSHEET",len(fits),"fits",len(turns),"posts",sum(int(z["passed"])for z in fits),"passes")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"] and not sys.flags.optimize
    check()
