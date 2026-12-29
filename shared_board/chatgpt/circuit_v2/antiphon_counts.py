"""ANTIPHON. Distinguish the two command meanings from picking the right speaker."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from antiphon_cases import (ARMS,TRAIN,scope,prior,PANELS,SINGLE,DIRECTIONS,pin,audit,plain)
from swivel_counts import (rows,by_arm,alone,contrast,compare,solo_change,summary,KINDS_BY_PANEL)
from stencil_counts import verify_one, RAW as earlier
RAW=(*earlier,"plain")
PAIRS=(("choice","repeat"),("choice","slice"),("choice","alone"),
       ("repeat","slice"),("repeat","alone"),("slice","alone"))


def single(i,a,data):
    assert len(data)==len(DIRECTIONS)==32
    grouped=defaultdict(list)
    for n,(r,s,(j,m,t,y)) in enumerate(zip(data,plain(),DIRECTIONS,strict=True)):
        assert (r["seed"],r["arm"],r["j"],r["text"])==(i,a,n,pin(s)) and y==n%2
        verify_one([r["decision"],r["lead"],r["gap"]],[r[f"l{k}"]for k in range(4)])
        grouped[m,t].append((j,y,r["decision"]))
    out=[]
    for (m,t),part in sorted(grouped.items()):
        assert len(part)==8
        yes={(j,y)for j,y,d in part if y==d}
        out.append(dict(seed=i,arm=a,family=SINGLE[m],pair=t,n=8,correct=len(yes),
                        paired=sum((j,0)in yes and (j,1)in yes for j in range(4)),
                        missed=sum(y==0 and d!=0 for j,y,d in part),
                        unwanted=sum(y==1 and d!=1 for j,y,d in part)))
    return out


def practice(table):
    steps=by_arm(table["steps"])
    fits=table["fits"]
    assert [q["arm"]for q in fits]==list(ARMS)
    assert len(table["steps"])==4*1024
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
        assert fit["aux"]==sum(s["aux"]for s in logs)and fit["tail"]==sum(s["correct"]for s in logs[-32:])
        if a=="choice":
            assert fit["aux"]==0 and all(not s["padded"]and s["base"]==s["total"]for s in logs)
        else:
            assert all(s["targets"]==pin([0,1]*16) and s["padded"]>=s["aux"]>0 for s in logs)
            assert all(abs(4*(s["total"]-s["base"])-s["extra"])<24 for s in logs)
        dst,=[m for m in table["models"]if m["arm"]==a]
        assert fit["end"]==dst["weights"]and fit["final"]==dst["file"]
    assert len({pin([r["padded"]for r in steps[a]])for a in TRAIN})==1
    assert [s["aux"]for s in steps["alone"]]==[s["aux"]for s in steps["slice"]]
    assert fits[2]["aux"]==8*audit(fits[0]["seed"])["single"]["words"]
    for key in ("batch","pieces","mirror","active","more","terms","voice"):
        assert len({pin([s[key]for s in steps[a]])for a in ARMS})==1


def margins(left,right,cl,cr,label):
    assert label in ("solo","plain")
    if label=="solo":
        changes=solo_change(left,right)
    else:
        assert len(left)==len(right)==32
        assert all((x["text"],x["j"])==(y["text"],y["j"])for x,y in zip(left,right))
        newly=lambda t:sum(x["j"]%2==t and x["decision"]==t!=y["decision"] for x,y in zip(left,right))
        changes=dict(unsafe=newly(1),lost=newly(0))
    def pairs(rows,f):
        return sum(q["paired"]for q in rows if not f or q["family"]==f)
    focus="recombined"if label=="solo"else "seen"
    return dict(panel=label,**changes,delta=pairs(cr,None)-pairs(cl,None),
                main=pairs(cr,focus)-pairs(cl,focus),after=pairs(cr,focus))


def total(table):
    out=dict(groups=[],summary=[],wording=[],changes=[],gates=[],solo=[],role=[],mirrors=[],single_changes=[],simple=[])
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
        assert run["previous"]==0 and run["unique"]==audit(i)["fresh"]["count"]
        ratings,records,checks,switched={},{},{},{}
        individual={}
        raw={"solo":by_arm(data["singles"]),"plain":by_arm(data["plain"])}
        tests=by_arm(data["items"])
        solo_cases=raw["solo"]
        assert len(data["items"])==len(ARMS)*96 and len(data["singles"])==len(ARMS)*48
        assert tests["choice"][:72]==[q for q in rows("items","stencil")if q["seed"]==i and q["arm"]=="choice"]
        assert solo_cases["choice"]==[q for q in rows("singles","stencil")if q["seed"]==i and q["arm"]=="choice"]
        for m in data["models"]:
            a=m["arm"]
            assert m["trials"]==pin(tests[a]) and m["single"]==pin(solo_cases[a])
            details=alone(i,a,solo_cases[a])
            group,totals,phrases,u,v=summary(i,a,tests[a])
            scores,both=contrast(i,a,tests[a][72:],scope.FAMILIES,scope.CROSS,scope.block)
            switched[a]={q["family"]:q["switched"]for q in both}
            short=single(i,a,raw["plain"][a])
            assert m["plain"]==pin(raw["plain"][a])
            individual[a]=dict(plain=short,solo=details)
            ratings[a]=int(all(r["correct"]==8 for r in details+short) and
                           all(q["complete"]>=22 and q["quiet_failed"]==0 and q["go_missed"]<=2 for q in totals))
            records[a]=u,v
            for o,l in (("groups",group),("summary",totals),("wording",phrases),("solo",details),
                        ("simple",short),("role",scores),("mirrors",both)):out[o].extend(l)
        for b,a in PAIRS:
            tag=dict(seed=i,base=b,arm=a)
            safe=True
            for label,src in raw.items():
                tally=margins(src[b],src[a],individual[b][label],individual[a][label],label)
                out["single_changes"].append(dict(**tag,**tally))
                safe &= not tally["unsafe"]and tally["lost"]<=2 and tally["delta"]>=0
                if label=="solo":safe &= tally["delta"]>=4 and tally["main"]>=2
                else:safe &= tally["after"]>=7
            for p in PANELS:
                for f in KINDS_BY_PANEL[p]:
                    r=compare(records[b],records[a],p,f)
                    delta=r["repaired"]-r["spoiled"]
                    good=not r["unsafe"]and r["lost"]<=2 and (p in ("swivel","stencil")or delta>=0)
                    shift=(switched[a][f]-switched[b][f])if p=="swivel"else 0
                    safe &= good
                    if p=="swivel"and f=="scope":safe &= shift>=12
                    if p=="stencil"and f=="recombined":safe &= delta>=6
                    out["changes"].append(dict(**tag,panel=p,family=f,delta=delta,
                                          shift=shift,safe=int(good),**r))
            checks[b,a]=safe
        for a in ARMS:
            passed=a=="alone"and all(checks[b,a]for b in ("choice","repeat"))
            pairs=lambda t:sum(r["paired"]for r in individual[a][t])
            out["gates"].append(dict(seed=i,arm=a,scope=switched[a]["scope"],tested=int(a=="alone"),
                       solo=pairs("solo"),plain=pairs("plain"),relative=int(passed),
                       absolute=ratings[a],candidate=int(passed and ratings[a])))
    return out


def verify():
    data=total({k:list(rows(k,"antiphon"))for k in RAW})
    for k,v in data.items():assert v==list(rows(k,"antiphon")),k
    for q in data["gates"]:print("ANTIPHON gate",*q.values())


if __name__=="__main__":verify()
