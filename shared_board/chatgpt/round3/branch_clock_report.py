"""R3XC. Verify rate invariance and paired outcomes from the saved bits."""
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from branch_clock import LAWS,SCHEDULE
from branch_clock_test import OUT,SITE,SALTS,N,TAGS


def decode(raw,alphabet="01"):
    assert len(raw)==2*N and set(raw)<=set(alphabet)
    return [int(v) for v in raw]


def pair(v):
    left,right=v[:N],v[N:]
    return sum(a*b for a,b in zip(left,right,strict=True))


def recount():
    rows=[]
    evidence={}
    for tag in TAGS:
        d=json.loads((SITE/(tag+".json")).read_text())
        parent=json.loads((OUT/"R3XR"/(tag+"_fit.json")).read_text())
        assert d["tag"]==tag and d["worlds"]==N and parent["model"]==d["model"]
        cases={(v["salt"],v["law"],v["schedule"]):v for v in d["cases"]}
        assert len(cases)==len(d["cases"])==len(LAWS)*len(SALTS)*len(SCHEDULE)
        for salt in SALTS:
            original=cases[salt,"samples","10"]
            for law in LAWS:
                ref=cases[salt,law,"10"]
                for freq in SCHEDULE:
                    p=cases[salt,law,freq]
                    assert p["proof"]==evidence.setdefault(salt,p["proof"])
                    limits=decode(p["first"],"123456789")
                    earlier=decode(p["earlier"])
                    later=decode(p["later"])
                    assert all(a==int(b<c) and z==int(b>c) for a,b,c,z in
                               zip(earlier,limits,decode(original["first"],"123456789"),later,strict=True))
                    assert set(p["bits"])=={"point","word","draw","decline"}
                    counts={k:pair(decode(raw)) for k,raw in p["bits"].items()}
                    diff=sum(decode(p["changed"]))
                    if freq=="10":
                        assert p["maximum"]==p["mean_tv"]==0. and not diff
                    if not diff:
                        assert ref["bits"]==p["bits"] and ref["first"]==p["first"]
                    assert p["drift"]<=1.e-5
                    stable=p["maximum"]<=1.e-6 and not diff
                    done=min(counts.values())>=.9*N
                    rows.append(dict(model=tag[0]+"_"+law,seed=tag[-1],salt=salt,freq=freq,
                          peak=p["maximum"],mean_tv=p["mean_tv"],peak_tv=p["peak_tv"],
                          drift=p["drift"],changed=diff,changed_discrete=sum(decode(p["original"])),
                          earlier=sum(earlier),later=sum(later),mean_first=sum(limits)/(2*N),
                          no_hit=limits.count(9),**counts,stable=int(stable),task=int(done),
                          passed=int(stable and done)))
    assert len(set(evidence.values()))==len(SALTS)
    with (SITE/"per_panel.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for k in LAWS:
        part=[x for x in rows if x["model"].endswith("_"+k)]
        print(k,len(part),sum(x["passed"] for x in part),sum(x["task"] for x in part),
              max(x["peak"] for x in part))
    return rows


if __name__=="__main__":
    recount()
