"""STITCHCLOCK. Compare arrival, retention and repair timing on public synthetic choices."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flystitch_public import answer,table
LAYOUTS=("measured","local","tied","gru5")
LENGTHS=(12,48)


def arrived(rows,key,den,percent):
    return next((r["step"]for j,r in enumerate(rows[:-2])
                 if all(v[key]*100>=den*percent for v in rows[j:j+3])),-1)


def analyze(t):
    seq=[tuple(map(int,v["changes"][1:].split("_")))for v in table("flystitch","events")][:64]
    assert len(seq)==64
    labels={n:"".join("abcdef"[answer(i,s[-n:])]for s in seq for i in range(6))for n in LENGTHS}
    tag=lambda x:(x["arm"],x["seed"])
    refs={(tag(z),z["step"]):z for z in table("flystitch","steps")if z["mode"]=="linked"}
    end=defaultdict(list)
    for z in table("flystitch","groups"):
        if z["mode"]=="linked"and z["j"]<32:end[tag(z),z["length"]].append(z["answers"])
    rows=defaultdict(list)
    for v in t["series"]:rows[tag(v),v["length"]].append(v)
    expected=set()
    for s in t["fits"]:
        a,i=k=tag(s)
        assert a in LAYOUTS and i in (1,2,3)
        if not s["confirmed"]:continue
        for n in LENGTHS:
            vals=rows[k,n]
            expected.add((k,n))
            assert len(vals)==33
            prev=None
            for j,z in enumerate(vals):
                step=z["step"]
                assert 16*j==step
                assert z["model"]==(refs[k,step]["end"]if step else s["entry"])
                assert z["practice"]==sum(refs[k,tick]["right"]for tick in range(max(0,step-16)+1,step+1))
                text=z["final"].replace(".","")
                assert len(text)==384 and set(text)<=set("abcdefx")
                correct=[int(x==y)for x,y in zip(text,labels[n],strict=True)]
                assert sum(correct)==z["right"]and sum(all(correct[h:h+12])for h in range(0,384,12))==z["both"]
                if j==32:assert text=="".join(end[k,n])and z["model"]==s["last"]
                if prev is not None:
                    change=[u-v for u,v in zip(correct,prev,strict=True)]
                    t["changes"].append(dict(arm=a,seed=i,length=n,step=step,repairs=change.count(1),
                                             spoils=change.count(-1)))
                prev=correct
            mastery=arrived(vals[1:],"practice",16*104,99)
            when=arrived(vals,"right",384,90)
            gap=when-mastery if min(mastery,when)>=0 else -999
            phase=vals[mastery//16]["right"]if mastery>=0 else -1
            t["timing"].append(dict(arm=a,seed=i,length=n,mastery=mastery,arrival=when,lag=gap,
                early=phase,final=z["right"],both=z["both"],best=max(x["right"]for x in vals),
                retained=int(all(x["right"]>=346 for x in vals[-3:]))))
    assert expected==set(rows)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in ("series","fits"):t[k]=list(table("stitchclock",k))
    assert t["fits"]
    analyze(t)
    for k in ("changes","timing"):assert list(table("stitchclock",k))==t[k]
    print("STITCHCLOCK",len(t["fits"]),len(t["series"]),len(t["timing"]))
