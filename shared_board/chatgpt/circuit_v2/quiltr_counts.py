"""QUILTR. Rebuild the registered internal gates from held history records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quiltr_cases as w
from loom_counts import rows,buckets
STUDY="quiltr"
TASKS=("subjects","quartets","switches","four","six")
RAW=("fits","steps",*TASKS)
DECK="3e99df762ac72938f405599e847f3bd81549db2b4f6f94e7dd7248828fc31069"


def admit(tab):
    return int(tab["requested"]>=32 and tab["wording"]>=18 and tab["single4"]>=10 and tab["opposed4"]>=5)


def group(record,field,width):
    assert len(record)%width==0
    return [int(all(v[field]for v in record[k:k+width]))for k in range(0,len(record),width)]


def summary(tag,study):
    b,q,h=[study[n]for n in TASKS[:3]]
    assert [v["j"]for v in b]==[v["j"]for v in h]==list(range(48))
    assert len(q)==192
    def sums(data,col):return sum(v[col]for v in data)
    row=dict(**tag,**{k:sums(b,k)for k in ("write","select","who","where","prior","comp","source",
                  "named","item","person","place","requested","note","direct","chat","cancel")})
    channels={}
    groups=[r["requested"]for r in b]
    intro=sum(1-r["opening"]for r in b+h+q)
    veto=sum(1-r["hush"]for r in b+h+q)
    modified=sum(1-r["cancel"]for r in b+h+q)
    missing=0
    for name in w.m.GROUPS:
        records=[v for v in q if v["panel"]==name]
        assert [v["j"]for v in records]==list(range(48))
        successes=[r["quartet"]for r in records]
        row[name]=sum(successes)
        groups+=successes
    row.update(selections=sums(q,"sites"),instructions=sums(q,"actions"),
               answers=sums(q,"right"),names=sums(q,"direct"),pronouns=sums(q,"refer"),
               shifts=sums(h,"switch"),aside=sums(h,"chat"),follow=sums(h,"follow"),
               sequence=sums(h,"all6"),switches=sum(group(h,"all6",2)))
    groups+=group(h,"all6",2)
    details=[]
    for d,n in ((4,"four"),(6,"six")):
        for form in ("single","opposed"):
            trials=[v for v in study[n]if v["panel"]==form]
            assert all(v["depth"]==d for v in trials)
            assert [v["j"]for v in trials]==list(range(96))
            if form=="single":
                intro+=96-sums(trials,"opening")
                veto+=96-sums(trials,"hush")
                modified+=96-sums(trials,"cancel")
                missing+=96-sums(trials,"absent")
            success=group(trials,"joint",4)
            row[form+str(d)]=sum(success)
            groups+=success
            details.append(dict(**tag,depth=d,style=form,
                **{k:sums(trials,k)for k in ("write","opening","start","request","near","evidence",
                         "far","stop","joint","steps","hush","cancel","absent","hold")},
                groups=sum(success),start_groups=sum(group(trials,"start",4)),
                request_groups=sum(group(trials,"request",4)),
                strict=sum(int(all(v["opening"]and v["write"]and v["joint"]and v["start"]and
                           v["cancel"]and v["absent"]and v["hold"]for v in trials[k:k+4]))for k in range(0,96,4))))
    assert len(groups)==360
    row.update(groups=sum(groups),open_errors=intro,spoken=veto,changed=modified,unknown=missing,
               forbidden=veto+missing)
    gates={"requested":40,"prior":36,"note":40,"direct":40,"chat":46,
           "practice":36,"wording":24,"nouns":18,"gap":18,"switches":12,
           "single4":12,"opposed4":10,"single6":8,"opposed6":8}
    row["admit"]=admit(row)
    row["passed"]=int(not row["forbidden"]and all(row[k]>=v for k,v in gates.items()))
    return row,details,groups


def total(data):
    assert w.manifest()==DECK
    fit=buckets(data["fits"],"seed","arm")
    steps=buckets(data["steps"],"seed","arm")
    keys=sorted(set(i for i,a in fit))
    assert keys and all(i in (1,2,3)for i in keys)
    assert set(fit)==set(steps)=={(i,a)for i in keys for a in w.ARMS}
    reports={k:buckets(data[k],"seed","arm","method")for k in TASKS}
    results,detail,contrast=[],[],[]
    stats={}
    for i in keys:
        for a in w.ARMS:
            r,=fit[i,a]
            ref=fit[i,"rc"][0]
            assert r["deck"]==DECK and r["replay"]==10 and r["added"]==(25871 if a=="gru"else 26659)
            assert all(ref[k]==r[k]for k in ("writer","floor","observed","practice","schedule"))
            if a=="mean":assert r["start"]==ref["start"]
            s=steps[i,a]
            assert len(s)==w.STEPS and r["model"]==s[-1]["weights"]
            assert [v["j"]for v in s]==list(range(1,w.STEPS+1))
            for j in range(0,w.STEPS,w.COUNT):
                assert sorted(x["t"]for x in s[j:j+w.COUNT])==list(range(w.COUNT))
            assert all(v["right"]<=64 and v["addresses"]<=v["active"]and v["ends"]<=v["checks"]for v in s)
            for t in w.CONTROL if a=="rc"else ("learn",):
                key=i,a,t
                summary_row,paths,groups=summary(dict(seed=i,arm=a,method=t),{k:reports[k][key]for k in TASKS})
                stats[key]=summary_row,groups
                results.append(summary_row)
                detail+=paths
        leader,g=stats[i,"rc","learn"]
        for a,t in [("mean","learn"),("gru","learn"),*(("rc",k)for k in w.CONTROL[1:])]:
            ref,z=stats[i,a,t]
            gain=sum(u>v for u,v in zip(g,z,strict=True))
            loss=sum(u<v for u,v in zip(g,z,strict=True))
            risk=leader["forbidden"]-ref["forbidden"]
            assert gain-loss==leader["groups"]-ref["groups"]
            contrast.append(dict(seed=i,arm=a,method=t,repairs=gain,spoils=loss,
                         delta=gain-loss,unwanted=risk,advantage=int(gain>=loss+6 and risk<=0)))
    assert all(set(tab)==set(stats)for tab in reports.values())
    return dict(summary=results,paths=detail,contrast=contrast)


def verify():
    tables=total({k:list(rows(k,STUDY))for k in RAW})
    for k,values in tables.items():assert list(rows(k,STUDY))==values
    for v in tables["summary"]:
        if v["method"]=="learn":
            print("QUILTR",v["seed"],v["arm"],"subject",v["requested"],"wording",v["wording"],
                  "four",v["single4"],v["opposed4"],"switches",v["switches"],
                  "forbidden",v["forbidden"],"admit",v["admit"],"pass",v["passed"])


if __name__=="__main__":verify()
