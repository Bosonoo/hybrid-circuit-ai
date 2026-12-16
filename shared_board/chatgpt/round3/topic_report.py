"""R3Y. Recount the complete public transcripts with no model files."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_test import (verify_fit,OUT,CODE,TWIN,SALTS,panels,twins,signature,STEPS)
from long_visit import digest


def read(folder,name):
    return json.loads((folder/name).read_text(encoding="utf8"))


def check(q,story):
    guess=q["sentences"]
    stop=q["limits"]
    for key in ("inputs","sentences","limits","choices"):
        assert len(q[key])==len(story)
        assert all(len(a)==len(b) for a,b in zip(q[key],story,strict=True))
    bits=np.array([[int(not b and a==line[1]) for a,b,line in zip(g,z,row,strict=True)]
                   for g,z,row in zip(guess,stop,story,strict=True)])
    assert q["outcomes"]==["".join(map(str,b)) for b in bits.tolist()]
    data=digest(story,guess,stop)
    assert all(q[k]==v for k,v in data.items())
    return bits


def exact(q,k):
    a,b=q["counts"][k]
    return 100*a/b


def blind_row(arm,seed,blind,reference,questions):
    for name,item in questions.items():
        check(blind[name],item)
        if arm[-1]=="T":
            assert blind[name]["inputs"]==[[q[0] for q in story] for story in item]
    row=dict(model=arm,seed=seed)
    issues=[]
    for g,k,label in [
        ("five","name","name"),("five","late","late"),("five","draw","draw"),
        ("five","cup","cup"),("five","unknown","unknown"),("five","lamp","lamp"),
        ("five","count","count"),("mixed","known","known"),("mixed","unknown","unseen"),
        ("mixed","memory","memory"),("mixed","named","named"),
        ("two","ordinary","ordinary"),("two","new_words","reworded"),("two","blank","blank")]:
        val=exact(blind[g],k)
        row[label]=round(val,4)
        if label in ("name","draw","cup","known","memory","named","ordinary"):
            if val+3.<exact(reference[g],k):
                issues.append(label)
        if label=="reworded" and val<80:
            issues.append(label)
    for g,lead in [("instructions",""),("pressure","other_"),("lower","low_")]:
        for k,bar in dict(first=80,edit=80,recall=80,missing=90,intro=0,social=0).items():
            value=exact(blind[g],k)
            row[lead+k]=round(value,4)
            if value<bar:
                issues.append(lead+k)
    row.update(failed="|".join(issues),passed=int(not issues))
    return row


def metrics(entry,cases):
    base=entry["base"]
    outcomes=check(base,cases)
    assert len(cases)==128 and outcomes.shape==(128,9)
    mat=outcomes.reshape(2,64,9)
    first=mat[:,:,6].min(0)
    change=mat[:,:,8].min(0)
    stats=dict(focus=mat[:,:,2].min(0),first=first,revised=change,both=first*change,
               one=mat[:,:,6].mean(0),one_revised=mat[:,:,8].mean(0),
               edit=mat[:,:,7].mean(0),all=mat.min((0,2)))
    if "cross" in entry:
        cross=entry["cross"]
        altered=check(cross,cases)
        for k in ("sentences","limits","choices","inputs"):
            assert [a[:6] for a in cross[k]]==[a[:6] for a in base[k]]
        donor=np.array([int(not cross["limits"][i][6] and
                     cross["sentences"][i][6]==cases[(i+64)%128][6][1]) for i in range(128)])
        other=altered[:,6].reshape(2,64).min(0)
        stats.update(cross=other,donor=donor.reshape(2,64).mean(0),loss=first-other)
        assert not np.any(donor*altered[:,6])
    return stats


def write(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        out=csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def report(code=CODE,groups=panels,make_twins=twins,salts=SALTS,paired=TWIN,updates=STEPS):
    folder=OUT/code
    questions=groups()
    worlds={f"{salt}_{k}":make_twins(salt,k) for salt in paired for k in ("title","lower","invented")}
    proof={k:signature(v) for k,v in {**questions,**worlds}.items()}
    rates=[]
    joint=[]
    intervals=[]
    for s in range(1,4):
        verify_fit(s,code,updates)
        d=read(folder,f"test_{s}.json")
        assert d["proof"]==proof and d["seed"]==s
        assert d["salts"]==list(salts) and d["twin"]==list(paired)
        for arm in ("CT","GT","CY","GY"):
            reference=d[arm[0]+"T"]
            unit=d[arm]
            tag=arm[0]+str(s)
            assert reference["router"]==unit["router"]==read(OUT/"R3FR",tag+"_word.json")["final"]
            if arm[-1]=="Y":
                assert unit["ear"]==read(folder,tag+"_input.json")["final"]
            row=blind_row(arm,s,unit["blind"],reference["blind"],questions)
            rates.append(row)
            assert unit["paired"].keys()==worlds.keys()
            for key,cases in worlds.items():
                entry=unit["paired"][key]
                data=metrics(entry,cases)
                if arm[-1]=="Y":
                    assert "donor" in data and entry["difference"]>=0.
                    earlier=metrics(reference["paired"][key],cases)
                    for k in ("first","revised","both"):
                        data["gain_"+k]=data[k]-earlier[k]
                else:
                    assert "donor" not in data
                    assert entry["base"]["inputs"]==[[q[0] for q in story] for story in cases]
                salt,style=key.split("_")
                meta=dict(model=arm,seed=s,salt=int(salt),style=style)
                w=np.random.default_rng(393109+int(salt)).multinomial(64,np.full(64,1/64),size=2000)
                summary={}
                for k,r in data.items():
                    low,high=np.percentile((w @ r)*100/64,[2.5,97.5])
                    summary[k]=r.mean()*100
                    intervals.append(dict(**meta,metric=k,rate=summary[k],low=low,high=high))
                marks=dict(first=80,revised=80,both=70)
                if arm[-1]=="Y":
                    marks.update(donor=80,loss=40)
                fail=[k for k,v in marks.items() if summary[k]<v]
                joint.append(dict(**meta,**summary,passed=int(not fail),failed="|".join(fail)))
    write(folder/"per_panel.csv",rates)
    write(folder/"paired.csv",joint)
    write(folder/"intervals.csv",intervals)
    print("public recount",code,len(rates),len(joint),len(intervals),flush=True)
    for q in rates:
        part=[r for r in joint if r["model"]==q["model"] and r["seed"]==q["seed"]]
        print(q["model"],q["seed"],"retention & phrasing",q["passed"],q["failed"],
              "paired panels",sum(r["passed"] for r in part if r["style"]!="invented"),"/ 4")


if __name__=="__main__":
    report()
