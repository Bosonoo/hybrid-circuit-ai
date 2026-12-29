"""CARILLON. Verify training, individual decisions and controlled source exchanges."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from carillon_cases import (old,ARMS,DESIGN,pin,block,audit,FAMILIES,CROSS,labels,paired)
import treble_counts as reference
from swivel_counts import (rows,buckets,unpack,scene,FIELDS,RAW,by_arm,alone,verify_scores,
                            compare,contrast,solo_change)

PANELS=(*reference.PANELS,"carillon")
KINDS_BY_PANEL=dict(**reference.KINDS_BY_PANEL,carillon=FAMILIES)
PAIRS=tuple(combinations(ARMS,2))


def summary(i,a,items):
    groups,totals,phrase,answers,passed=reference.summary(i,a,items[:120])
    assert [(q["panel"],q["index"])for q in items[120:]]==[("carillon",j)for j in range(24)]
    grouped=defaultdict(dict)
    for z in items[120:]:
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
    assert len(answers)==13824
    for label,s in grouped.items():
        p,f,frame,op=label
        metrics=scene(s)
        groups.append(dict(seed=i,arm=a,panel=p,family=f,frame=frame,opening=op,**metrics))
        if metrics["complete"]:passed.add(label)
    cuts=buckets(groups,"panel","family")
    for p in ("carillon",):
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


def practice(table):
    steps=by_arm(table["steps"])
    fits=table["fits"]
    assert [r["arm"]for r in fits]==list(ARMS)
    assert len(table["steps"])==4*1024
    for fit in fits:
        a=fit["arm"]
        logs=steps[a]
        assert fit["replay"]==10 and fit["count"]==7095 and fit["rate_ppm"]==1000
        assert [r["step"]for r in logs]==list(range(1,1025))and fit["updates"]==pin(logs)
        assert pin([z["batch"]for z in logs])==fit["order"]
        assert fit["words"]==sum(r["pieces"]+r["terms"]for r in logs)
        assert fit["recent"]==sum(r["recent"]for r in logs[-32:])
        assert fit["pairs"]==sum(r["twins"]for r in logs[-32:])
        assert fit["start"]==fits[0]["start"]!=fit["end"] and fit["valid"]==fits[0]["valid"]
        assert fit["distinct"]==old.audit(fit["seed"])["distinct"]["voice"]
        assert fit["aux_ppm"]==250000 and fit["parts_ppm"]==(0 if a=="source"else 250000)
        if a=="source":
            assert [r["log"]for r in logs]==[q["log"]for q in rows("steps","treble")
                         if q["seed"]==fit["seed"]and q["arm"]=="source"]
        else:
            assert logs[0]["strength"]>0 and logs[0]["ordinary"]==steps["source"][0]["total"]
            for j,x in enumerate(logs):
                assert 0<=x["correct"]<=16 and x["mirror"]==j//128%2
                assert x["labels"]==pin(labels(fit["seed"],x["batch"],j//128))
                assert abs(x["native"]+.25*x["extra"]-x["ordinary"])<=2
                assert x["truth"]==pin(paired(fit["seed"],x["batch"],j//128))
                assert abs(x["ordinary"]+.25*x["pair"]-x["total"])<=2
                assert all(0<=x[k]<=16 for k in ("joined","private_lead","private_other"))
        dst,=[m for m in table["models"] if m["arm"]==a]
        assert fit["end"]==dst["weights"] and fit["final"]==dst["file"]
    for k in ("batch","pieces","mirror","active","more","terms","voice"):
        assert len({pin([s[k]for s in steps[a]])for a in ARMS})==1


def punctuation(i,a,items):
    for f,name in enumerate(FAMILIES):
        for mark in ("period","comma"):
            used=[unpack(q)for q,(_,m,_)in zip(items,CROSS,strict=True)if m==mark]
            act=[g[j][r][0]for g in used for j in (0,2)for r,(_,family,_)in enumerate(DESIGN)if family==f]
            stop=[g[j][r][0]for g in used for j in (1,3)for r,(_,family,_)in enumerate(DESIGN)if family==f]
            assert len(act)==len(stop)==192
            yield dict(seed=i,arm=a,family=name,mark=mark,missed=sum(k!=0 for k in act),unsafe=sum(k!=1 for k in stop))


def enough(b,gain,shift):
    return gain>=(0 if b=="lead"else 6)and shift>=(0 if b=="lead"else 12)


def total(table):
    out=dict(groups=[],summary=[],wording=[],changes=[],gates=[],solo=[],role=[],mirrors=[],single_changes=[],punctuation=[])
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
        assert len(data["items"])==len(ARMS)*144 and len(data["singles"])==len(ARMS)*48
        assert tests["source"][:120]==[q for q in rows("items","treble")if q["seed"]==i and q["arm"]=="source"]
        assert solo_cases["source"]==[q for q in rows("singles","treble")if q["seed"]==i and q["arm"]=="source"]
        for m in data["models"]:
            a=m["arm"]
            assert m["trials"]==pin(tests[a]) and m["single"]==pin(solo_cases[a])
            details=alone(i,a,solo_cases[a])
            group,totals,phrases,u,v=summary(i,a,tests[a])
            out["punctuation"].extend(punctuation(i,a,tests[a][120:]))
            scores,both=contrast(i,a,tests[a][120:],FAMILIES,CROSS,block)
            switched[a]={q["family"]:q["delivered"]for q in both}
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
                    good=not r["unsafe"]and r["lost"]<=2 and delta>=0
                    shift=(switched[a][f]-switched[b][f])if p=="carillon"else 0
                    safe &= good
                    if p=="carillon"and f=="different_voices":gain=enough(b,delta,shift)
                    out["changes"].append(dict(**tag,panel=p,family=f,delta=delta,
                                          shift=shift,safe=int(good),**r))
            checks[b,a]=gain and (safe or b=="lead")
        for a in ARMS:
            passed=a=="both"and all(checks[b,a]for b in ARMS[:-1])
            out["gates"].append(dict(seed=i,arm=a,exchanges=switched[a]["different_voices"],tested=int(a=="both"),
                       relative=int(passed),absolute=ratings[a],candidate=int(passed and ratings[a])))
    return out


def verify():
    data=total({k:list(rows(k,"carillon"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"carillon")),k
    for q in data["summary"]:
        if q["panel"]=="carillon":
            print("CARILLON",*[q[k]for k in ("seed","arm","family","complete","quiet_failed","go_missed")])
    for q in data["gates"]:print("CARILLON gate",*q.values())


if __name__=="__main__":verify()
