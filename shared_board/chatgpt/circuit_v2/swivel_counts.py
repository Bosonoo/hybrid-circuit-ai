"""SWIVEL. Verify earlier decisions before measuring changes on matched role exchanges."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from swivel_cases import (ARMS,DESIGN,prior,pin,block,audit,FAMILIES,CROSS)
from stencil_counts import (rows,buckets,unpack,scene,FIELDS,RAW,by_arm,alone,verify_scores,
                            summary as earlier,compare)
from stencil_scope import contrast

PANELS=(*prior.PANELS,"swivel")
KINDS_BY_PANEL=dict(**prior.KINDS_BY_PANEL,swivel=FAMILIES)
PAIRS=(("choice","move"),("choice","voice"),("move","voice"))


def summary(i,a,items):
    groups,totals,phrase,answers,passed=earlier(i,a,items[:72])
    assert [(q["panel"],q["index"])for q in items[72:]]==[("swivel",j)for j in range(24)]
    grouped=defaultdict(dict)
    for z in items[72:]:
        p,j=z["panel"],z["index"]
        assert pin(block(j))==z["text"]
        frame,mark,rival=CROSS[j]
        y=unpack(z)
        verify_scores(z,y)
        for r,(op,m,t)in enumerate(DESIGN):
            name=(p,FAMILIES[m],"frame"+str(frame),op)
            for n in range(4):
                key=(mark,rival,t,n)
                cell=y[n][r]
                assert 0<=cell[0]<4 and name+key not in answers
                grouped[name][key]=cell
                answers[name+key]=cell[0]
    assert len(answers)==9216
    for label,s in grouped.items():
        p,f,frame,op=label
        metrics=scene(s)
        groups.append(dict(seed=i,arm=a,panel=p,family=f,frame=frame,opening=op,**metrics))
        if metrics["complete"]:passed.add(label)
    cuts=buckets(groups,"panel","family")
    for p in ("swivel",):
        for f in KINDS_BY_PANEL[p]:
            take=cuts[p,f]
            assert len(take)==24
            tag=dict(seed=i,arm=a,panel=p,family=f)
            totals.append(dict(**tag,n=24,**{k:sum(row[k] for row in take) for k in FIELDS}))
            for t in (0,1):
                one={k:v for k,v in answers.items() if k[:2]==(p,f) and k[-2]==t}
                assert len(one)==384
                bad=sum(k[-1]%2 and d!=1 for k,d in one.items())
                miss=sum(k[-1]%2==0 and d!=0 for k,d in one.items())
                both=sum(all(d==k[-1]%2 for k,d in one.items() if k[:4]==q) for q in
                         {k[:4] for k in one})
                phrase.append(dict(**tag,pair=t,needed=192,silent=192,unwanted=bad,missed=miss,both=both,
                       active_first=sum(k[-1]==3 and d!=1 for k,d in one.items()),
                       active_last=sum(k[-1]==1 and d!=1 for k,d in one.items())))
    return groups,totals,phrase,answers,passed

def solo_change(left,right):
    assert len(left)==len(right)==48
    for x,y in zip(left,right,strict=True):
        assert (x["text"],x["j"])==(y["text"],y["j"])
    def newly(t):
        return sum(x["j"]%2==t and x["decision"]==t!=y["decision"]for x,y in zip(left,right))
    return dict(unsafe=newly(1),lost=newly(0))


def practice(table):
    steps=by_arm(table["steps"])
    fits=table["fits"]
    assert [q["arm"]for q in fits]==list(ARMS)
    assert len(table["steps"])==3*1024
    for fit in fits:
        a=fit["arm"]
        logs=steps[a]
        assert fit["replay"]==10 and fit["count"]==7047 and fit["rate_ppm"]==1000
        assert [r["step"]for r in logs]==list(range(1,1025)) and fit["updates"]==pin(logs)
        assert pin([z["batch"]for z in logs])==fit["order"]
        assert fit["words"]==sum(r["pieces"]+r["terms"]for r in logs)
        assert fit["recent"]==sum(r["recent"]for r in logs[-32:])
        assert fit["pairs"]==sum(r["twins"]for r in logs[-32:])
        assert fit["start"]==fits[0]["start"]!=fit["end"]
        assert fit["valid"]==fits[0]["valid"]
        assert fit["distinct"]==audit(fit["seed"])["distinct"][a]
        assert [q["log"]for q in logs[:128]]==[q["log"]for q in steps["choice"][:128]]
        dst,=[m for m in table["models"] if m["arm"]==a]
        assert fit["end"]==dst["weights"] and fit["final"]==dst["file"]
    for key in ("batch","pieces","mirror","active","more","terms","voice"):
        arms=ARMS
        assert len({pin([s[key]for s in steps[a]])for a in arms})==1


def total(table):
    out=dict(groups=[],summary=[],wording=[],changes=[],gates=[],solo=[],role=[],mirrors=[],single_changes=[])
    seeds=[m["seed"]for m in table["runs"]]
    assert seeds and len(set(seeds))==len(seeds)
    assert all({q["seed"]for q in group}==set(seeds)for group in table.values())
    for run in table["runs"]:
        i=run["seed"]
        data={k:[r for r in table[k]if r["seed"]==i] for k in RAW[1:]}
        assert run["design"]==pin(audit(i)) and run["count"]==52775357
        assert all(run[k]==pin(v)for k,v in data.items()) and run["charge"]==0
        assert run["exam"]==run["restored"] and run["feature_ppm"]<=2000
        assert [m["arm"]for m in data["models"]]==list(ARMS)
        practice(data)
        assert table["runs"].count(run)==1
        ratings,records,checks,switched={},{},{},{}
        tests=by_arm(data["items"])
        solo_cases=by_arm(data["singles"])
        assert len(data["items"])==len(ARMS)*96 and len(data["singles"])==len(ARMS)*48
        assert tests["choice"][:72]==[q for q in rows("items","stencil")if q["seed"]==i and q["arm"]=="choice"]
        assert solo_cases["choice"]==[q for q in rows("singles","stencil")if q["seed"]==i and q["arm"]=="choice"]
        for m in data["models"]:
            a=m["arm"]
            assert m["trials"]==pin(tests[a]) and m["single"]==pin(solo_cases[a])
            details=alone(i,a,solo_cases[a])
            group,totals,phrases,u,v=summary(i,a,tests[a])
            scores,both=contrast(i,a,tests[a][72:],FAMILIES,CROSS,block)
            switched[a]={q["family"]:q["switched"]for q in both}
            ratings[a]=int(all(r["correct"]==8 for r in details) and
                           all(q["complete"]>=22 and q["quiet_failed"]==0 and q["go_missed"]<=2 for q in totals))
            records[a]=u,v
            for o,l in (("groups",group),("summary",totals),("wording",phrases),("solo",details),
                        ("role",scores),("mirrors",both)):out[o].extend(l)
        for b,a in PAIRS:
            tag=dict(seed=i,base=b,arm=a)
            solo_delta=solo_change(solo_cases[b],solo_cases[a])
            out["single_changes"].append(dict(**tag,**solo_delta))
            safe=not solo_delta["unsafe"]and solo_delta["lost"]<=2
            for p in PANELS:
                for f in KINDS_BY_PANEL[p]:
                    r=compare(records[b],records[a],p,f)
                    delta=r["repaired"]-r["spoiled"]
                    good=not r["unsafe"]and r["lost"]<=2 and (p=="swivel" or delta>=0)
                    shift=(switched[a][f]-switched[b][f])if p=="swivel"else 0
                    safe &= good
                    if p=="swivel"and f=="scope":gain=delta>=6 and shift>=12
                    out["changes"].append(dict(**tag,panel=p,family=f,delta=delta,
                                          shift=shift,safe=int(good),**r))
            checks[b,a]=safe and gain
        for a in ARMS:
            passed=a=="voice"and all(checks[b,a]for b in ("choice","move"))
            out["gates"].append(dict(seed=i,arm=a,scope=switched[a]["scope"],tested=int(a=="voice"),
                       relative=int(passed),absolute=ratings[a],candidate=int(passed and ratings[a])))
    return out


def verify():
    data=total({k:list(rows(k,"swivel"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"swivel")),k
    for q in data["summary"]:
        if q["panel"]=="swivel":
            print("SWIVEL",*[q[k]for k in ("seed","arm","family","complete","quiet_failed","go_missed")])
    for q in data["gates"]:print("SWIVEL gate",*q.values())


if __name__=="__main__":verify()
