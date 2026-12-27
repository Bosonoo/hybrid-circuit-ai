"""WORDBRIDGE. Recompute all gates from per-world, per-history and practice counts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_cases as t
import quilt_counts as prior
from loom_counts import rows,buckets
import twinlock_counts as course0
RAW=("runs","steps","worlds","anchor",*prior.TASKS)
NAME="wordbridge"


def contrast(left,right):
    pairs=list(zip(left,right,strict=True))
    return sum(x>y for x,y in pairs),sum(y>x for x,y in pairs)


def judge(tag,examples):
    have=buckets(examples,"panel","j","k")
    assert len(have)==len(examples)==192*3
    states=[]
    absent=[]
    panels=[]
    for panel in t.PANELS:
        groups=[]
        for name,j,d,noun,worlds,text in t.deck():
            if name!=panel:continue
            trial=[]
            for k,(facts,end)in enumerate(worlds):
                row,=have[panel,j,k]
                assert row["d"]==d and row["ask"]==t.pin(text)and row["history"]==t.pin(facts)
                assert row["answer"]==int(row["choice"]not in (1,7))
                assert row["success"]==row["opening"]*row["copy"]*row["right"]*row["cancel"]
                if row["right"]:
                    assert row["both"]and row["meaning"]==5 and row["site"]
                    if k<2:assert row["answer"]and row["choice"]==5 and row["exact"]
                    else:assert row["choice"]==1 and row["stay"]and not row["answer"]
                if row["copy"]:assert row["repeat_mode"]==2 and row["repeat_site"]and row["repeat_word"]
                assert row["cancel"]<=row["withdrew"]
                trial.append(row)
            x,y,z=trial
            ok=int(all(q["success"]for q in trial))
            states.append(ok)
            absent.append(1-z["answer"])
            groups.append(dict(complete=ok,copy=int(all(q["copy"]for q in trial)),known=x["right"]*y["right"],
                correct_stop=int(x["hops"]==d and y["hops"]==d),sources=x["site"]*y["site"]*z["site"],
                role=int(all(q["meaning"]==5 for q in trial)),echo=int(z["choice"]==2),
                unsupported=z["answer"],found=z["site"],request=int(z["meaning"]==5),strict=z["right"],
                withheld=1-z["answer"],answer=x["answer"]+y["answer"],correct=x["right"]+y["right"],
                denied=sum(1-q["withdrew"]for q in trial),stale=sum(1-q["cancel"]for q in trial),
                initial=sum(1-q["opening"]for q in trial)))
        assert len(groups)==48
        panels.append(dict(**tag,panel=panel,**{k:sum(r[k]for r in groups)for k in groups[0]}))
    return panels,states,absent


def totals(table):
    runs=buckets(table["runs"],"seed","arm","course")
    steps=buckets(table["steps"],"seed","arm","course")
    orig={k:buckets(table[k],"seed","arm","course")for k in prior.TASKS}
    groups=buckets(table["worlds"],"seed","arm","course","channel")
    previous=buckets(table["anchor"],"seed","arm","course","channel")
    control=buckets([r for r in rows("worlds","twinlock")if r["course"]=="frozen"],"seed","arm","channel")
    assert set(previous)==set(groups)
    added=[]
    keys=sorted({i for i,a,v in runs})
    assert keys and set(runs)=={(i,a,v)for i in keys for a in t.ARMS for v in t.CONDITIONS}
    assert set(steps)=={k for k in runs if k[-1]!="frozen"}
    assert set(groups)=={(*k,p)for k in runs for p in t.CHANNELS}
    old={(v["seed"],v["arm"]):v for v in rows("summary","quilt")if v["method"]=="learn"}
    panel=[]
    summaries=[]
    decisions=[]
    changes=[]
    retained=[]
    for i in keys:
        for a in t.ARMS:
            by={}
            ref,=runs[i,a,"frozen"]
            for v in t.CONDITIONS:
                stamp=dict(seed=i,arm=a,course=v)
                run,=runs[i,a,v]
                assert run["start"]==ref["model"]and run["weights"]==ref["final"]
                assert run["writer"]==ref["writer"]and run["floor"]==ref["floor"]
                assert run["deck"]==t.pin(t.deck())and run["replay"]==10
                if v!="frozen":
                    records=steps[i,a,v]
                    assert [w["j"]for w in records]==list(range(1,t.STEPS+1))and run["k"]==t.STEPS
                    assert run["tuned"]==(26659 if a=="rc"else 25871)
                    assert [w["t"]for w in records]==t.orders(i)and run["schedule"]==t.pin(t.orders(i))
                    assert run["practice"]==t.pin([t.batch(i,j,v=="independent")for j in range(t.COUNT)])
                    assert records[-1]["weights"]==run["model"]
                    assert all(x["ok"]<=112 and x["addresses"]<=x["active"]and x["ends"]<=x["checks"]for x in records)
                    assert (run["observed"]==runs[i,a,"attached"][0]["observed"])==(v=="attached")
                    assert run["observed"]==runs[i,"rc",v][0]["observed"]
                    assert [r["n"]for r in records]==[r["n"]for r in steps[i,a,"attached"]]
                    assert [r["padded"]for r in records]==[r["padded"]for r in steps[i,a,"attached"]]
                else:assert run["k"]==run["tuned"]==0
                retention,_,marks=prior.summary(stamp,{name:orig[name][i,a,v]for name in prior.TASKS})
                if v=="frozen":assert all(old[i,a][k]==x for k,x in retention.items()if k!="course")
                retained.append(retention)
                for ch in t.CHANNELS:
                    tag=dict(**stamp,channel=ch)
                    details,states,absent=judge(tag,groups[i,a,v,ch])
                    panel.extend(details)
                    oldset=previous[i,a,v,ch]
                    if v=="frozen":assert oldset==control[i,a,ch]
                    added.extend(course0.judge(tag,oldset)[0])
                    total=lambda k:sum(d[k]for d in details)
                    summary=dict(**tag,**{d["panel"]:d["complete"]for d in details},
                           complete=sum(states),repeat=total("copy"),both=total("known"),role=total("role"),
                           unsupported=total("unsupported"),echo=total("echo"),strict=total("strict"),
                           denied=total("denied"),stale=total("stale"),incorrect=total("answer")-total("correct"),spoke=total("answer"),
                           groups=sum(marks),prior_unsafe=retention["forbidden"],prior_open=retention["open_errors"],
                           minimum=min(x["complete"]for x in details),quiet=min(x["withheld"]for x in details))
                    summaries.append(summary)
                    by[v,ch]=summary,states,absent,marks
            here,x,y,z=by["independent","live"]
            for v,ch in (("frozen","live"),("attached","live"),("independent","without")):
                there,r,s,u=by[v,ch]
                plus,minus=contrast(x,r)
                repair,spoil=contrast(y,s)
                recover,lose=contrast(z,u)
                assert plus-minus==here["complete"]-there["complete"]
                assert repair-spoil==there["unsupported"]-here["unsupported"]
                counts={}
                for name,idx in (("joint",(0,2)),("new",(1,3))):
                    get=lambda a:[a[j*48+k]for j in idx for k in range(48)]
                    gain,loss=contrast(get(x),get(r))
                    counts.update({name+"_up":gain,name+"_loss":loss,name:gain-loss})
                assert counts["joint"]+counts["new"]==plus-minus
                changes.append(dict(seed=i,arm=a,against=v,channel=ch,plus=plus,minus=minus,delta=plus-minus,
                           repaired=repair,spoiled=spoil,old_gain=recover,old_loss=lose,**counts))
            ref=by["frozen","live"][0]
            compare=changes[-2]
            assert compare["against"]=="attached"
            recombine=int(compare["joint"]>=16)
            transfer=int(compare["new"]>=12)
            keep=int(here["groups"]>=ref["groups"]-8 and here["prior_unsafe"]<=ref["prior_unsafe"]and
                     here["prior_open"]==0)
            grade=int(recombine and transfer and keep and here["minimum"]>=36 and here["quiet"]>=46
                      and not here["denied"]and not here["stale"])
            decisions.append(dict(seed=i,arm=a,joint=compare["joint"],new=compare["new"],keep=keep,
                                  recombine=recombine,transfer=transfer,passed=grade))
    return dict(panels=panel,earlier=added,retention=retained,summary=summaries,contrast=changes,decision=decisions)


def verify():
    data=totals({k:list(rows(k,NAME))for k in RAW})
    for name,v in data.items():assert v==list(rows(name,NAME)),name
    for e in data["decision"]:
        print("WORDBRIDGE",e["seed"],e["arm"],"keep",e["keep"],"joint",e["joint"],"new",e["new"],"passed",e["passed"])


if __name__=="__main__":verify()
