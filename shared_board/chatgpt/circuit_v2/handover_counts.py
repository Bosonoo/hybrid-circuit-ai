"""HANDOVER public audit. Count opposite decisions together and charge every paired loss."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from handover_exam import (cases,schedule,before,target,audit,pin,label)
from handover_cases import ARMS,TRAIN,PANELS

RAW=("runs","fits","steps","tests")
SIGNALS=("selected","cue","site","read","depth","logical","expected","inner","opposite","gap",
         "margin","drives","shift","mass","silent")
OLD=("native","known","novel")
CHALLENGE=(*PANELS,"purposes")
MEASURES=("total","active","route","request","wait","correct","ready","aim","located","inner",
          "other","ordinary","near","far","story","incorrect_route","withheld","unwanted","complete")


def score(q,y,where,marker,length):
    a=q["selected"]
    assert a in range(4)and q["expected"]==length and q["read"]==6
    assert 0<=q["depth"]<=q["logical"]<=6
    assert q["inner"]+q["opposite"]<=1 and q["inner"]in (0,1)and q["opposite"]in (0,1)
    if y<2:
        assert length==0 and q["inner"]==q["opposite"]==q["gap"]==0 and marker==where==-1
    else:
        assert 0<length<=6 and where>=0 and marker>=0
        if q["inner"]:assert q["gap"]>=1
    right=int(a==y)
    complete=int(right and (y<2 or q["inner"]and q["site"]==where and q["depth"]==length))
    return dict(total=1,active=int(y!=1),route=int(y>=2),request=int(y==0),wait=int(y==1),
          correct=right,ready=int(y>=2 and a>=2),aim=int(y>=2 and q["cue"]==marker),
          located=int(y>=2 and q["site"]==where),inner=q["inner"],other=q["opposite"],
          ordinary=int(a==0),near=int(y==a==2),far=int(y==a==3),story=int(y==a==0),
          incorrect_route=int(y==0 and a>=2),withheld=int(y==a==1),
          unwanted=int(y==1 and a!=1),complete=complete)


def joined(i,j,part):
    expected=schedule(i,j)
    assert len(part)==len(expected)
    data=defaultdict(dict)
    for idx,((panel,n,k,text,y,where),r)in enumerate(zip(expected,part,strict=True)):
        assert (r["j"],r["idx"],r["panel"],r["n"],r["k"],r["request"],r["goal"])==(j,idx,panel,n,k,pin(text),y)
        length=target(i,j,y)[1]
        marker=label(text,y)
        line={a:{v:r[a+"_"+v]for v in SIGNALS}for a in ARMS}
        for a,q in line.items():
            if a in ("paired","restricted"):
                assert q["shift"]<=10000
                assert all(q[z]==line["direct"][z]for z in ("cue","site"))
            if a=="direct":assert q["shift"]==0
            packet=score(q,y,where,marker,length)
            labels=[panel]
            if panel=="history":
                item=before.deck(i)[n]
                role=item["turns"][k][0]
                labels=["native","native_"+role]
                if role=="route":labels.append("early"if item["first"]else "late")
                if item["scene"]=="direct" and role=="story":labels.append("direct_stories")
            if panel=="purpose":
                labels=["purposes"]
                if k<12:labels.append("known_use")
                else:labels.append("branch_stop" if y==1 else "branch_go")
            for name in labels:data[name,idx][a]=packet
    assert all(len({q["bank"]for q in part if q["panel"]==name})==1 for name in (*PANELS,"purpose","known","novel"))
    out=[]
    for p in sorted({z for z,k in data}):
        records=[v for (name,k),v in data.items() if name==p]
        ref=[v["direct"]for v in records]
        for a in ARMS:
            group=[v[a]for v in records]
            sums={k:sum(v[k]for v in group)for k in MEASURES}
            assert sums["unwanted"]+sums["withheld"]==sums["wait"]
            old_new=list(zip(ref,group,strict=True))
            delta={}
            for key in ("complete","correct","inner","story","withheld"):
                delta[key+"_gain"]=sum(u[key]<v[key]for u,v in old_new)
                delta[key+"_loss"]=sum(u[key]>v[key]for u,v in old_new)
            delta["active_loss"]=sum(u["active"] and u["correct"]>v["correct"]for u,v in old_new)
            out.append(dict(seed=i,j=j,panel=p,arm=a,**sums,**delta,
                       choice=int(sums["correct"]==len(records)),all=int(sums["complete"]==len(records))))
    return out


def decide(s):
    a="complete"
    def all_(b,p):return s[b,p]["all"]
    level=min(all_(a,p)for p in PANELS)>=18
    gain=min(all_(a,"fresh")-all_(b,"fresh")for b in ("direct","repeat"))
    compare=min(all_(a,p)-all_("paired",p)for p in PANELS)
    denied=sum(s[a,p]["unwanted"]for p in CHALLENGE)
    lost=sum(s[a,p]["withheld_loss"]for p in OLD)
    active=sum(s[a,p]["active_loss"]for p in OLD)
    inner=sum(s[a,p]["inner_loss"]for p in OLD)
    ordinary=s[a,"direct_stories"]["story"]
    worst=min(s[a,p]["inner"]-s["direct",p]["inner"]for p in ("early","late","known","novel"))
    intended=int(level and gain>=6 and compare>=0)
    preserved=int(denied==lost==0 and active<=2 and inner<=2 and worst>=0 and ordinary>=22)
    return dict(level=int(level),gain=gain,versus=compare,denied=denied,lost=lost,active=active,
           inner=inner,ordinary=ordinary,worst=worst,primary=intended,stable=preserved,advance=intended*preserved)


def train(fits,steps,prior):
    assert [q["arm"]for q in fits]==list(TRAIN)
    assert len(steps)==4096 and len({v["initial"]for v in fits})==1 and len({v["final"]for v in fits})==4
    words=[]
    for f in fits:
        s=[q for q in steps if q["arm"]==f["arm"]]
        assert f["parameters"]==(291 if f["arm"]in ("restricted","paired")else 7047)
        assert f["replay"]==10 and f["rows"]==pin(s) and f["lr_ppm"]==1000
        assert [q["step"]for q in s]==list(range(1,1025))
        assert all(q["n"]==q["new_n"]==32 and q["new_live"]==16 for q in s)
        assert s[-1]["weights"]==f["final"]
        words.append(([q["new_pieces"]for q in s],[(q["pieces"],q["batch"],q["mirror"])for q in s]))
    assert words[0]==words[1] and words[2]==words[3] and words[0][1]==words[2][1]
    assert sum(words[2][0])==prior["words"]*8


def analyse(table):
    seeds=[r["seed"]for r in table["runs"]]
    assert seeds and len(set(seeds))==len(seeds)and set(seeds)<={1,2,3}
    assert all(set(v["seed"]for v in data)==set(seeds)for data in table.values())
    native={(v["seed"],v["n"],v["k"]):v for v in rows("history","crosscheck")}
    purposes={(v["seed"],v["j"],v["k"]):v for v in rows("items","crosscheck")}
    result={k:[]for k in ("groups","summary","gates")}
    for r in table["runs"]:
        i=r["seed"]
        d={k:[v for v in table[k] if v["seed"]==i]for k in RAW[1:]}
        assert all(pin(v)==r[k]for k,v in d.items())
        prior=cases.audit(i)
        assert pin(prior)==r["study"]and audit(i)==r["deck"]and r["exam"]==r["repeat"]
        assert r["charge"]==0 and max(r["ms"],r["again"])<3600000
        train(d["fits"],d["steps"],prior)
        assert len(d["tests"])==3072 and {q["j"]for q in d["tests"]}==set(range(24))
        for q in d["tests"]:
            if q["panel"] not in ("history","purpose"):continue
            u=native[i,q["n"],q["k"]]if q["panel"]=="history"else purposes[i,q["j"],q["k"]]
            assert q["request"]==u["request"] and q["direct_selected"]==u["order"]
            assert all(q["direct_"+k]==u[k]for k in ("cue","site","depth","read","logical"))
        groups=[u for j in range(24)for u in joined(i,j,[v for v in d["tests"]if v["j"]==j])]
        result["groups"].extend(groups)
        summary={}
        for a in ARMS:
            for p in sorted({x["panel"]for x in groups}):
                q=[z for z in groups if z["arm"]==a and z["panel"]==p]
                assert [v["j"]for v in q]==list(range(24))
                base={(z["j"]):z for z in groups if z["arm"]=="direct"and z["panel"]==p}
                stats={k:sum(z[k]for z in q)for k in q[0]if k not in ("seed","j","panel","arm")}
                gain=sum(z["all"]>base[z["j"]]["all"]for z in q)
                loss=sum(z["all"]<base[z["j"]]["all"]for z in q)
                if p in PANELS:assert stats["total"]==384
                summary[a,p]=dict(seed=i,arm=a,panel=p,**stats,gained=gain,spoiled=loss)
        result["summary"].extend(summary.values())
        result["gates"].append(dict(seed=i,**decide(summary)))
    return result


def verify():
    out=analyse({k:list(rows(k,"handover"))for k in RAW})
    for k,d in out.items():assert list(rows(k,"handover"))==d,k
    for r in out["summary"]:
        if r["panel"]in (*PANELS,"native_story","native_route","known","novel"):
            print("HANDOVER",*[r[k]for k in ("seed","arm","panel","all","choice","complete","total",
                  "inner","story","unwanted")])
    for v in out["gates"]:print("HANDOVER gate",v)


if __name__=="__main__":verify()
