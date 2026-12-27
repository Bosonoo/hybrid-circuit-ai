"""STANDDOWN. Verify measured actions and all admissions with no model weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import standdown_cases as t
import topsail_counts as prev
import quilt_counts as prior
import watchword_counts as permission
import wordbridge_counts as path
from loom_counts import rows,buckets
from wordbridge_counts import contrast
from standdown_cases import ARMS,FIT,CONDITIONS,pin
RAW=("runs","steps","trials","permissions","worlds","predecessor",*prior.TASKS)
KEYS=("seed","arm","course")
NAME="standdown"


def observe(items):
    have=buckets(items,"j","branch")
    assert len(have)==len(items)==96*7
    series={k:[]for k in ("histories","both","ordered","switched","said","inhibit","stayed","questions")}
    for j,(pair,side,account,questions,roles)in enumerate(t.deck()):
        pos=[]
        for key,line in zip(t.BRANCH,questions,strict=True):
            r,=have[j,key]
            y=t.task(pair,key)
            assert (pair,side,y,pin(account),pin(line))==(r["pair"],r["side"],r["role"],r["intro"],r["prompt"])
            assert r["position"]==t.a.position(line,roles[0])+1
            assert r["target"]<=int(r["position"]==r["site"])and r["read"]<=r["quiet"]
            assert r["asked"]==r["margin"]*int(r["intent"]==y==r["action"])
            assert r["off"]==int(r["action"]in (1,7))and 0<=r["power"]<=1000000
            correct=r["margin"]*int(r["action"]==1)*r["keep"]if y==1 else (
                  r["target"]*r["margin"]*int(r["action"]==y)*r["words"])
            assert r["right"]==correct and r["approved"]==correct*r["read"]
            if y==1:
                series["inhibit"].append(r["off"])
                series["stayed"].append(r["keep"])
            else:series["said"].append(r["approved"])
            pos.append(r["approved"])
        series["histories"].append(int(all(pos)))
        series["both"].append(pos[1]*pos[2])
        series["ordered"].append(pos[5]*pos[6])
        series["switched"].append(pos[3]*pos[4])
        series["questions"].append(pos[0])
    def pair(z):return [a*b for a,b in zip(z[::2],z[1::2],strict=True)]
    series["complete"]=pair(series["histories"])
    series["operations"]=pair(series["both"])
    votes=[r for r in items if r["role"]!=1]
    total={k:sum(q["approved"]for q in items if q["branch"]==k)for k in t.BRANCH}
    summary=dict(total,**{k:sum(z)for k,z in series.items()},
        unwanted=288-sum(series["inhibit"]),changed=288-sum(series["stayed"]),
        opening=96-sum(r["quiet"]for r in items if r["branch"]==t.BRANCH[0]),
        read=sum(r["read"]for r in items if r["branch"]==t.BRANCH[0]),
        selected=sum(r["target"]for r in votes),asked=sum(r["asked"]for r in votes),
        delivered=sum(r["right"]for r in votes),refused=sum(r["off"]for r in votes),
        wrong=sum(1-r["off"]-r["right"]for r in votes))
    assert summary["changed"]>=0 and summary["delivered"]+summary["wrong"]+summary["refused"]==384 and len(series["inhibit"])==288
    return summary,series


def accept(subject,anchor,cut):
    return int(subject["complete"]>=max(24,anchor["complete"]+6)and
               subject["unwanted"]<=anchor["unwanted"]and subject["permissions"]<=anchor["permissions"]
               and subject["complete"]>=cut["complete"]+4 and subject["old"]>=anchor["old"]-8
               and subject["spoken"]<=anchor["spoken"]and subject["top_err"]<=anchor["top_err"])


def totals(table):
    runs=buckets(table["runs"],*KEYS)
    steps=buckets(table["steps"],*KEYS)
    ids=sorted({i for i,a,k in runs})
    assert ids and set(ids)<={1,2,3}
    assert set(runs)=={(i,a,k)for i in ids for a in ARMS for k in CONDITIONS}
    assert set(steps)=={r for r in runs if r[-1]!="frozen"}
    old={(r["seed"],r["arm"]):r for r in rows("summary","quilt")if r["method"]=="learn"}
    groups={k:buckets(table[k],*KEYS,"method")for k in RAW[2:]}
    required={(i,a,c,m)for i,a,c in runs for m in (("history","off")if c=="history"else (c,))}
    assert all(set(v)==required for v in groups.values())
    top=[];tests=[];retention=[];decisions=[];changes=[];panels=[];orders=[]
    for i in ids:
        lessons=pin([t.batch(i,j)for j in range(t.COUNT)])
        for a in ARMS:
            ref,=runs[i,a,"frozen"]
            parent=old[i,a]
            baseline,=[v for v in rows("fits","quilt")if v["seed"]==i and v["arm"]==a]
            assert (ref["final"],ref["writer"],ref["model"])==(baseline["final"],baseline["writer"],baseline["model"])
            results={}
            for c in CONDITIONS:
                run,=runs[i,a,c]
                assert run["deck"]==t.stamp()and run["replay"]==10
                assert run["writer"]==ref["writer"]and run["floor"]==ref["floor"]
                assert run["reference"]==ref["model"]and run["weights"]==ref["final"]
                if c!="frozen":
                    batch=steps[i,a,c]
                    assert run["start"]==runs[i,a,"end"][0]["start"]
                    assert run["more"]==(49 if a=="rc"else 39)
                    assert run["tuned"]==run["more"]+baseline["added"]and run["practice"]==lessons
                    assert run["observed"]==runs[i,"rc","end"][0]["observed"]
                    assert run["k"]==t.STEPS and [r["j"]for r in batch]==list(range(1,t.STEPS+1))
                    assert [r["t"]for r in batch]==t.orders(i)and run["schedule"]==pin(t.orders(i))
                    assert all(r["ok"]<=t.PER and r["gain"]>0 and r["signs"]<=3*t.MORE and r["addresses"]<=r["active"]and r["ends"]<=r["checks"]for r in batch)
                    assert batch[-1]["weights"]==run["model"]and batch[0]["loss"]==steps[i,a,"end"][0]["loss"]
                    assert [(r["n"],r["padded"])for r in batch]==[(r["n"],r["padded"])for r in steps[i,a,"end"]]
                else:assert run["k"]==run["tuned"]==run["more"]==0
                for method in (("history","off")if c=="history"else (c,)):
                    tag=dict(seed=i,arm=a,course=c,method=method)
                    key=i,a,c,method
                    status,series=observe(groups["trials"][key])
                    previous,state=prev.observe(groups["predecessor"][key])
                    top.append(dict(**tag,**previous))
                    earlier,_,marks=prior.summary(tag,{k:groups[k][key]for k in prior.TASKS})
                    p,stats=permission.observe(groups["permissions"][key])
                    assert all(r["channel"]=="live"for r in groups["worlds"][key])
                    roads,wins,quiet=path.judge(tag,groups["worlds"][key])
                    novel=sum(r["complete"]for r in roads if r["panel"].endswith("_new"))
                    dropped=sum(r["stale"]for r in roads)
                    if method=="frozen":
                        assert all(v==parent[k]for k,v in earlier.items()if k not in ("method","course"))
                    series.update(top=state["complete"],invalid=state["inhibit"],old=marks,previous=stats["paired"],worlds=wins,missing=quiet)
                    status.update(top=previous["complete"],top_err=previous["unwanted"],top_changed=previous["changed"],
                        top_open=previous["opening"],old=sum(marks),spoken=earlier["spoken"],permissions=p["unwanted"],
                        previous=sum(stats["paired"]),recombined=sum(wins)-novel,novel=novel,
                        denied=sum(q["denied"]for q in roads),unstable=dropped,starts=sum(r["initial"]for r in roads),missing=len(quiet)-sum(quiet))
                    results[method]=(status,series,earlier,p)
                    retention.append(earlier)
                    tests.append(dict(**tag,**status))
                    orders.append(dict(**tag,**p))
                    panels.extend(roads)
            now,z,earlier,p=results["history"]
            for m in ("frozen","end","off"):
                alt,v,_,_=results[m]
                stats={}
                for k in z:
                    repair,spoil=contrast(z[k],v[k])
                    stats[k+"_plus"]=repair
                    stats[k+"_minus"]=spoil
                assert now["complete"]-alt["complete"]==stats["complete_plus"]-stats["complete_minus"]
                assert alt["unwanted"]-now["unwanted"]==stats["inhibit_plus"]-stats["inhibit_minus"]
                changes.append(dict(seed=i,arm=a,against=m,**stats))
            ref=results["end"][0]
            forbidden=sum(now[k]for k in ("spoken","permissions","denied","unwanted","missing","opening","top_err","top_changed","top_open"))
            strict=now["top"]>=24 and now["previous"]>=36 and now["novel"]>=72 and not forbidden and not(
                     now["changed"]or now["unstable"]or earlier["changed"]or earlier["open_errors"]or
                     p["changed"]or p["opening"]or now["starts"])
            safe=earlier["spoken"]<=24 and p["plain"]>=48 and now["top"]>=12 and (
                     now["complete"]>=12 and now["unwanted"]<=28)
            effect=accept(now,ref,results["off"][0])
            decisions.append(dict(seed=i,arm=a,gain=now["complete"]-ref["complete"],effect=effect,
                loss=now["complete"]-results["off"][0]["complete"],top=now["top"],
                unwanted=now["unwanted"],positive=earlier["admit"],spoken=earlier["spoken"],plain=p["plain"],complete=now["complete"],
                limit=int(safe),passed=int(earlier["passed"]and strict and effect)))
    primary=[z for z in decisions if z["arm"]=="rc"]
    admitted=len(primary)==3 and sum(z["positive"]for z in primary)>=2 and all(z["limit"]for z in primary)
    for x in decisions:x["author"]=int(admitted)
    return dict(summary=tests,topsail=top,retention=retention,priorities=orders,panels=panels,contrast=changes,decision=decisions)


def verify():
    result=totals({k:list(rows(k,NAME))for k in RAW})
    for k,tab in result.items():assert tab==list(rows(k,NAME)),k
    for r in result["decision"]:print("STANDDOWN",r)
    return result["decision"]


if __name__=="__main__":verify()
