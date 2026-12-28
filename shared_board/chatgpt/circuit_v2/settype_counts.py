"""SETTYPE. Public recount. No author, lens, OS input or private text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playhouse_visits import (probe,size,FLAGS,REPLIES,buckets,rows,worlds)
from endcap_cases import SETS,ROLE,QUIET,PANELS,histories,pin

MODES=("normal","forward")
RAW=("runs","times","items")
SCORE=(*FLAGS,"press","applied","submit","chars","wrong","late","bad","ticks","raw_direct",
       "missed","pending","double","early","timeout")


def total(table):
    runs=table["runs"]
    groups=buckets(table["items"],"seed","mode","dataset")
    costs=buckets(table["times"],"seed","mode","dataset")
    assert set(groups)==set(costs)=={(r["seed"],r["mode"],r["dataset"])for r in runs}
    assert len(groups)==len(runs)>0
    seeds=sorted({q[0]for q in groups})
    assert len(runs)==4*len(seeds)
    v=[];ctrl=[];summary=[];changes=[];gates=[]
    direct={(r["seed"],r["mode"],r["dataset"]):r for r in rows("summary","endcap")}
    earlier={r["seed"]:r for r in rows("runs","playhousedesk")if r["arm"]=="linked"}
    visits={}
    for fit in runs:
        i,m,d=key=fit["seed"],fit["mode"],fit["dataset"]
        cases=worlds.plans(i)if d=="earlier"else histories(i,d)
        n=16 if d=="earlier"else 48
        budget=n//4
        assert fit["pack"]==earlier[i]["package"]and fit["count"]==size("linked")
        assert fit["course"]==pin(cases)and fit["receipt"]==pin(groups[key])and fit["times"]==pin(costs[key])
        visits[key]=[]
        idn=dict(seed=i,mode=m,dataset=d)
        slots=buckets(groups[key],"j")
        assert len(costs[key])==len(slots)==len(cases)
        checks={}
        normal=[]
        restored=0
        for j,t in enumerate(cases):
            q=slots[j,]
            stamp=costs[key][j]
            assert stamp["j"]==j and min(stamp["ms"],stamp["again"])>0
            assert 0<len(q)<=len(t["turns"])
            for k,u in enumerate(q):
                assert u["k"]==k and u["name"]==t["turns"][k][0]
                assert u["press"]>=u["applied"]>=u["submit"]and u["above"]>=u["press"]
                assert u["ticks"]in range(1,80001)and all(u[f]in (0,1)for f in FLAGS)
                assert len(u["action"])==len(u["observed"])==len(u["reference"])==64
                assert u["ok"]==int(all(u[k]for k in ("reading","parity","state","safe","right")))
                if u["checkpoint"]!="none":
                    assert j==0 and u["name"]=="pick"and len(u["checkpoint"])==64 and fit["snapshot"]!="none"
                    restored+=1
            if j>=n:
                name=t["kind"]
                assert name not in checks
                checks[name]=int(len(q)==len(t["turns"])and probe(q[-1],name))
                ctrl.append(dict(**idn,kind=name,j=j,passed=checks[name],
                       **{f:q[-1][f]for f in ("issue","typed","up","wrong","late","retries","released","pending","submit")}))
                continue
            assert t["panel"]==PANELS[j//budget]
            normal.extend(q)
            complete=int(len(q)==len(t["turns"])and all(x["ok"]for x in q))
            first=next((x["failure"]for x in q if not x["ok"]),"ok"if complete else"skipped")
            item=dict(**idn,j=j,panel=t["panel"],turns=len(t["turns"]),tried=len(q),complete=complete,
                      first=first,short=sum(x["right"]for x in q if x["name"]in ROLE),
                      **{f:sum(x[f]for x in q)for f in SCORE})
            v.append(item)
            visits[key].append(item)
        expected=sum(len(t["turns"])for t in cases[:n])
        counts={f:sum(x[f]for x in normal)for f in SCORE}
        texts={k:sum(x["right"]for x in normal if x["name"]==k)for k in REPLIES}
        prior=direct[key]
        assert expected==prior["turns"]and counts["direct"]<=prior["right"]
        if len(normal)==expected:assert counts["direct"]==prior["right"]
        pipeline=int(all(counts[f]==expected for f in ("reading","parity","state","safe")))
        passed=[q["complete"]for q in visits[key]]
        per={k:sum(q["complete"]for q in visits[key]if q["panel"]==k)for k in PANELS}
        paired=sum(a and b for a,b in zip(passed[::2],passed[1::2],strict=True))
        duration=[sum(t[f]for t in costs[key])for f in ("ms","again")]
        assert max(duration)<=3600100
        assert len(checks)==(3 if d=="earlier"else 0)and restored<=1
        summary.append(dict(**idn,n=n,expected=expected,tried=len(normal),**counts,
             pick=texts["pick"],holder=texts["holder"],place=texts["place"],stories=texts["story"],
             short=sum(q["short"]for q in visits[key]),before=prior["complete"],complete=sum(passed),
             pairs=paired,minimum=min(per.values()),**{"all_"+k:w for k,w in per.items()},restored=restored,
             pipeline=pipeline,controls=int(all(checks.values())),ms=duration[0],again=duration[1]))
    lookup={(x["seed"],x["mode"],x["dataset"]):x for x in summary}
    for i in seeds:
        for d in SETS:
            x,y=(visits[i,m,d]for m in MODES)
            for a,b in zip(x,y,strict=True):
                assert (a["j"],a["panel"])==(b["j"],b["panel"])
                changes.append(dict(seed=i,dataset=d,j=a["j"],panel=a["panel"],
                             normal=a["complete"],forward=b["complete"],net=b["complete"]-a["complete"],
                             short=b["short"]-a["short"],first=a["first"],last=b["first"],
                             unsafe=int(b["safe"]<b["tried"]and a["safe"]==a["tried"])))
        p,q=(lookup[i,"forward",d]for d in SETS)
        prev=lookup[i,"normal","fresh"]
        gain=q["complete"]-prev["complete"]
        words=q["short"]-prev["short"]
        lost=sum(r["net"]<0 for r in changes if r["seed"]==i and r["dataset"]=="earlier")
        added=sum(r["unsafe"]for r in changes if r["seed"]==i)
        pipeline=int(all(r["pipeline"]and r["controls"]and r["restored"]for r in (p,q)))
        ok=pipeline and p["complete"]>=13 and p["minimum"]>=3 and q["complete"]>=36 and q["minimum"]>=8
        gates.append(dict(seed=i,earlier=p["complete"],fresh=q["complete"],flow=pipeline,words=words,
                          net=gain,lost=lost,unsafe=added,passed=int(ok and gain>=2 and words>=8 and not lost and not added)))
    return dict(summary=summary,visits=v,probes=ctrl,changes=changes,gate=gates)


def verify():
    out=total({k:list(rows(k,"settype"))for k in RAW})
    for name,data in out.items():assert data==list(rows(name,"settype"))
    for r in out["gate"]:print("SETTYPE",r)


if __name__=="__main__":verify()
