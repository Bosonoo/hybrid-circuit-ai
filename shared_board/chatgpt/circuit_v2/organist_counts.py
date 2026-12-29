"""ORGANIST public audit. Count opposite decisions together and charge every paired loss."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from organist_exam import (cases,schedule,before,target,audit,pin,label)
from organist_cases import ARMS,TRAIN,PANELS

from handover_counts import RAW,SIGNALS,OLD,MEASURES,score
from scrutineer_counts import bits
CHALLENGE=(*PANELS,"purposes")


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



def compare(i,j,subset):
    assert len(subset)==16 and [v["k"]for v in subset]==list(range(16))
    p=subset[0]["panel"]
    assert p in PANELS
    scores={}
    for a in ARMS:
        group=[]
        for v in subset:
            y=v["goal"]
            assert v["panel"]==p and v["j"]==j
            entry=cases.block(i,j,p)[v["k"]]
            group.append(dict(goal=y,length=target(i,j,y)[1],where=entry[2],
                         **{k:v[a+"_"+k]for k in ("selected","site","depth","inner")}))
        scores[a]=bits(group)
    old=scores["control"]
    out=[]
    for a,v in scores.items():
        diff={}
        for k,z in v.items():
            diff[k+"_plus"]=(z&~old[k]).bit_count()
            diff[k+"_minus"]=(old[k]&~z).bit_count()
        out.append(dict(seed=i,j=j,panel=p,arm=a,**v,**diff))
    return out


def decide(s):
    fresh=PANELS[1:]
    a="both"
    group=lambda b,p:s[b,p]["all"]
    primary=min(group(a,p)for p in PANELS)
    gain=min(group(a,p)-group("control",p)for p in fresh)
    relative=min(group(a,p)-group(b,p)for b in ("choice","quiet")for p in fresh)
    def role(b):
        return int(all(s[b,p]["role_plus"]-s[b,p]["role_minus"]>=12 and
                       s[b,p]["role_minus"]<=2 for p in fresh))
    release=int(all(s["quiet",p]["withheld_plus"]>=12 and
                    not s["quiet",p]["withheld_minus"]for p in fresh))
    new=sum(s[a,p]["unwanted"]for p in CHALLENGE)
    quiet=sum(s[a,p]["withheld_loss"]for p in OLD)
    active=sum(s[a,p]["active_loss"]for p in OLD)
    reads=sum(s[a,p]["inner_loss"]for p in OLD)
    simple=s[a,"direct_stories"]["story"]
    worst=min(s[a,p]["inner"]-s["direct",p]["inner"]for p in ("early","late","known","novel"))
    intact=int(quiet==new==0 and reads<=2 and active<=2 and simple>=22 and worst>=0)
    intended=int(primary>=18 and gain>=6 and relative>=0 and role(a))
    return dict(minimum=primary,gain=gain,relative=relative,released=new,old=quiet,lost=active,
                lost_reads=reads,ordinary=simple,worst=worst,choice=role("choice"),cancel=release,
                both=role(a),retained=intact,performance=intended,advance=intended*intact)


def controls(i,d):
    old=list(r for r in rows("tests","handover")if r["seed"]==i)
    new=[r for r in d["tests"]if r["panel"]!="reserved"]
    assert len(new)==len(old)==3072
    for r,t in zip(new,old,strict=True):
        assert all(r[k]==t[k]for k in ("seed","j","panel","n","k","request","goal","bank"))
        for a,b in (("direct","direct"),("control","complete")):
            assert all(r[a+"_"+k]==t[b+"_"+k]for k in SIGNALS)
    a=[v for v in d["steps"]if v["arm"]=="control"]
    b=[q for q in rows("steps","handover")if q["seed"]==i and q["arm"]=="complete"]
    assert all(dict(r,arm="complete")==t for r,t in zip(a,b,strict=True))


def train(fits,steps,prior):
    assert [q["arm"]for q in fits]==list(TRAIN)
    assert len(steps)==4096 and len({v["initial"]for v in fits})==1 and len({v["final"]for v in fits})==4
    words=[]
    for f in fits:
        s=[q for q in steps if q["arm"]==f["arm"]]
        assert f["parameters"]==7047
        assert f["replay"]==10 and f["rows"]==pin(s) and f["lr_ppm"]==1000
        assert [q["step"]for q in s]==list(range(1,1025))
        assert all(q["n"]==q["new_n"]==32 and q["new_live"]==16 for q in s)
        assert s[-1]["weights"]==f["final"]
        words.append(([q["new_pieces"]for q in s],[(q["pieces"],q["batch"],q["mirror"])for q in s]))
    assert words[0]==words[1]==words[2]==words[3]
    assert sum(words[2][0])==prior["words"]*8


def analyse(table):
    seeds=[r["seed"]for r in table["runs"]]
    assert seeds and len(set(seeds))==len(seeds)and set(seeds)<={1,2,3}
    assert all(set(v["seed"]for v in data)==set(seeds)for data in table.values())
    result={k:[]for k in ("groups","pairs","summary","gates")}
    for r in table["runs"]:
        i=r["seed"]
        d={k:[v for v in table[k] if v["seed"]==i]for k in RAW[1:]}
        assert all(pin(v)==r[k]for k,v in d.items())
        prior=cases.audit(i)
        assert pin(prior)==r["study"]and audit(i)==r["deck"]and r["exam"]==r["repeat"]
        assert r["charge"]==0 and max(r["ms"],r["again"])<3600000
        train(d["fits"],d["steps"],prior)
        assert len(d["tests"])==3456 and {v["j"]for v in d["tests"]}==set(range(24))
        controls(i,d)
        pairs=[u for j in range(24)for p in PANELS for u in compare(i,j,[
               q for q in d["tests"]if q["j"]==j and q["panel"]==p])]
        result["pairs"].extend(pairs)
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
                for k in ("role","choice","exact","withheld","complete"):
                    for dkey in ("_plus","_minus"):
                        stats[k+dkey]=sum(v[k+dkey]for v in pairs if v["panel"]==p and v["arm"]==a)
                stats["roles"]=sum(v["role"].bit_count()for v in pairs if v["panel"]==p and v["arm"]==a)
                if p in PANELS:
                    assert stats["total"]==384
                    assert stats["all"]==sum(v["complete"]for v in pairs if v["panel"]==p and v["arm"]==a)
                summary[a,p]=dict(seed=i,arm=a,panel=p,**stats,gained=gain,spoiled=loss)
        result["summary"].extend(summary.values())
        result["gates"].append(dict(seed=i,**decide(summary)))
    return result


def verify():
    out=analyse({k:list(rows(k,"organist"))for k in RAW})
    for k,d in out.items():assert list(rows(k,"organist"))==d,k
    for r in out["summary"]:
        if r["panel"]in (*PANELS,"native_story","native_route","known","novel"):
            print("ORGANIST",*[r[k]for k in ("seed","arm","panel","all","choice","complete","total",
                  "inner","story","unwanted","roles")])
    for v in out["gates"]:print("ORGANIST gate",v)


if __name__=="__main__":verify()
