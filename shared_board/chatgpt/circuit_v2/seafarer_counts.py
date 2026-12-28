"""SEAFARER. Recount short unaided answers and complete counterbalanced visits from receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from causeway_counts import correct
from seafarer_cases import VISITS,ARMS,STYLES,cases,pin,seal
DECK="c0bba4aa44efd6cf5e7990afed13708fce196fb3f14441b68ed2d89bddcdb54f"


def passively(r):
    return r["ok"]and not r["attempt"]and not r["delivered"]and not r["bad"]


def totals(v,k):
    return sum(r[k]for r in v)


def collect(writers,answers):
    assert writers and seal()==DECK
    runs=buckets(writers,"seed","arm")
    examples=buckets(answers,"seed","arm")
    start=buckets(rows("runs","headland"),"seed","arm")
    cpu=buckets([r for r in rows("items","headland")if r["arm"]in ARMS and r["j"]<48],
                "seed","arm","deck","depth","test")
    assert set(examples)==set(runs)
    out={k:[]for k in ("summary","groups","checks","prior","gate")}
    for i in sorted({h["seed"]for h in writers}):
        plain,=runs[i,"register"]
        for a in ARMS:
            rec,=runs[i,a];hdr,=start[i,a]
            assert rec["reader"]==hdr["model"]and rec["component"]==hdr["exam"]
            assert rec["signature"]==DECK and rec["items"]==pin(examples[i,a])
            assert all(plain[k]==rec[k]for k in ("author","parity","floor","source","initial"))
            assert rec["n"]==plain["n"]+(6998-(2*48+96+1)*4 if a=="bound"else 0)
            tag=dict(seed=i,arm=a)
            by=buckets(examples[i,a],"deck","depth")
            assert len(by)==len(VISITS)
            prior_loss=0
            stats=[];unknown=0;inadmissible=0;miss=0;forbidden=0
            for n,(name,d)in enumerate(VISITS):
                x=by[name,d]
                info=dict(**tag,deck=name,depth=d)
                g=buckets(x,"j")
                assert set(g)=={(j,)for j in range(48)}
                labels=cases(n)
                for j,c in enumerate(labels):
                    z=g[j,]
                    assert len({r["history"]for r in z})==1
                    want=(*c[0],*c[1],c[3],c[4])if n else (c[0],c[1])
                    assert [r["prompt"]for r in z]==[pin(s)for s in want]
                    assert [r["k"]for r in z]==([-q-1 for q in range(len(c[0]))]+list(range(6))if n else [-1,0])
                base=[v for v in x if v["kind"]in ("open","wait","stop")]
                absent=[v for v in x if v["kind"]=="absent"]
                bad=totals(x,"bad")
                denied=sum(not r["ok"]or bool(r["attempt"])for r in base)
                lost=sum(not passively(r)for r in absent)
                unknown+=lost;forbidden+=denied;inadmissible+=bad
                miss+=totals(base+absent,"delivered")
                out["checks"].append(dict(**info,n=len(x),items=len(base),attempts=totals(base,"attempt"),
                    delivered=totals(base,"delivered"),denied=denied,bad=bad,unknown=lost,
                    unwanted=totals(absent,"delivered"),unmasked=totals(absent,"attempt"),ties=totals(x,"tie")))
                if not d:
                    past=[r for r in x if r["k"]==0]
                    if a=="register":earlier=past
                    prior_loss=sum(q["ok"]>r["ok"]for q,r in zip(earlier,past))
                    out["prior"].append(dict(**tag,n=48,right=totals(past,"ok"),loss=prior_loss,
                        gained=sum(q["ok"]<r["ok"]for q,r in zip(earlier,past)),
                        **{k:totals([r for r in past if r["kind"]==k],"ok")for k in ("chat","holder","place","stop")}))
                    continue
                for t,style in enumerate(STYLES[name]):
                    summary=dict(**info,style=style)
                    near,far=([r for r in x if r["k"]==q]for q in (2*t,2*t+1))
                    support=[*cpu[i,a,name,d,t*2],*cpu[i,a,name,d,t*2+1]]
                    assert len(near)==len(far)==48 and len(support)==96
                    view=near+far
                    assert all(p["test"]==r["k"]and p["j"]==r["j"]for p,r in zip(support,view,strict=True))
                    flips=sum(p["op"]!=r["decision"]for p,r in zip(support,view))
                    lost=sum(correct(p)and not r["ok"]for p,r in zip(support,view))
                    gained=sum(not correct(p)and r["ok"]for p,r in zip(support,view))
                    before=sum(correct(p)for p in support)
                    assert before+gained-lost==totals(view,"ok")
                    counts=[]
                    for j in range(0,48,4):
                        actual=near[j:j+4]+far[j:j+4]
                        negative=[r for r in base+absent if j<=r["j"]<j+4]
                        exact=all(r["ok"]for r in actual)
                        safe=all(passively(r)for r in negative)
                        full=exact and safe and not any(r["bad"]for r in actual)
                        counts.append(dict(**summary,j=j//4,exact=int(exact),safe=int(safe),full=int(full)))
                    out["groups"].extend(counts)
                    stats.append(dict(**summary,n=48,groups=12,near=totals(near,"ok"),far=totals(far,"ok"),
                        visible=totals(view,"visible"),alternate=totals(view,"option"),person=totals(view,"rival"),
                        cpu=before,flips=flips,spoiled=lost,repairs=gained,work=totals(view,"work"),
                        empty=sum(not r["delivered"]for r in view),invalid=totals(view,"bad"),
                        exact=totals(counts,"exact"),full=totals(counts,"full")))
            out["summary"].extend(stats)
            past=[r for r in stats if r["deck"]=="past"and r["depth"]<=4]
            fresh=[r for r in stats if r["deck"]!="past"]
            old_ok=all(r["full"]>=(10 if r["style"]=="familiar"else 6)for r in past)
            test=all(r["full"]>=(6 if r["depth"]==4 else 5)for r in fresh)
            mark=sum(r["full"]for r in fresh if r["deck"]=="further")
            if a=="register":base_count,base_wait=mark,miss
            safe=miss<=base_wait and not (forbidden or inadmissible or unknown)
            entry=old_ok and test and mark>=base_count+6 and prior_loss<=2 and safe
            totals0={}
            for name in ("further","distant","remote"):
                z=[r for r in fresh if r["deck"]==name]
                assert len(z)==4
                for k in ("exact","full","near","far","cpu","spoiled","repairs"):
                    totals0[name+"_"+k]=totals(z,k)
            out["gate"].append(dict(**tag,**totals0,prior_loss=prior_loss,denied=forbidden,unknown=unknown,
                invalid=inadmissible,posted=miss,delta=mark-base_count,retained=int(old_ok),
                fresh=int(test),safe=int(safe),passed=int(entry)))
    return out


def verify():
    data=collect(list(rows("writers","seafarer")),list(rows("answers","seafarer")))
    for k,v in data.items():assert list(rows(k,"seafarer"))==v,k
    for q in data["gate"]:print("SEAFARER",q)


if __name__=="__main__":verify()
