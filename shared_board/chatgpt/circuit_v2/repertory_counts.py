"""REPERTORY. Recount the fixed-dose histories. Only the final full review can qualify."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from playroom_cases import pin,course,SPECIAL,work
from matinee_cases import deck
from playroom_trials import play
from farshore_counts import change

TABLES=("runs","steps","guided","visits")
CASES=("practice","withdraw","direct","reword","other","cancel")
PARTS=("eligible","problem","action","result","literal","delivered","follow","mentions","quiet",
       "ended","excess","invalid","pieces")


def both(u):
    return sum(l*r for l,r in zip(u[::2],u[1::2],strict=True))


def total(runs,steps,guided,visits):
    K=("seed","arm","cycle")
    actions,teacher,replies=[buckets(d,*K)for d in (steps,guided,visits)]
    assert runs and len(runs)==len(actions)==len(teacher)==len(replies)
    baseline={(u["seed"],u["arm"]):u for name in ("longkeel","playroom")
              for u in rows("fits",name)if u["arm"]in ("twelve","aligned")}
    guide=[];panels=[];trans=[];checks=[]
    prior={}
    for r in sorted(runs,key=lambda t:(t["seed"],t["arm"],t["cycle"])):
        i,a,b=(r[t]for t in K)
        key=i,a,b;tag=dict(zip(K,key,strict=True))
        u,v,w=[t[key]for t in (actions,teacher,replies)]
        assert (len(u),len(v),len(w))==(640,480,192)
        assert (pin(u),pin(v),pin(w))==(r["steps"],r["guided"],r["visits"])
        assert [x["j"]for x in u]==list(range(1,641))
        assert [x["j"]for x in v]==[j for j in SPECIAL for _ in range(2)]
        assert course([dict(samples=x["samples"].split("/"))for x in u])==r["course"]
        assert u[-1]["model"]==r["trained"]and r["replay"]==10
        label="aligned"if a=="last"else"twelve"
        root=baseline[i,label]
        assert r["course"]==root["course"]and r["adjust"]==root["adjust"]
        if b==1:
            assert r["checkpoint"]==root["final"]and r["trained"]==root["model"]
        else:
            assert prior[i,a,b-1]["trained"]==r["first"]
        prior[key]=r
        for n,row in enumerate(v):
            assert row["k"]==n%2 and row["sample"]==pin(u[row["j"]-1]["samples"].split("/"))
            assert 0<=row["prefix"]<=row["correct"]<=row["n"]
            assert row["exact"]==int(row["prefix"]==row["n"])==int(row["correct"]==row["n"])
            assert 0<row["point"]<row["n"]
        guided_count={k:sum(x[k]for x in v)for k in ("n","correct","stop","exact","prefix","first","prefer","log")}
        paired={"pairs_"+k:both([x[k]for x in v])for k in ("first","exact","prefer")}
        train={k:sum(x[k]for x in u)for k in ("pieces","ordinary","joint","rehearsal","retained","ticks")}
        guide.append(dict(**tag,**guided_count,**paired,**train))
        data=buckets(w,"panel")
        assert set(data)=={(s,)for s in CASES}
        counts={}
        for name in CASES:
            group=data[name,]
            old=name in ("practice","withdraw")
            at=deck(i)if old else play(name)
            assert len(group)==len(at)
            for j,row in enumerate(group):
                assert row["j"]==j and row["prompt"]==pin(at[j])
                assert row["literal"]==row["problem"]*row["action"]*row["result"]
                assert row["delivered"]==row["literal"]*row["eligible"]
            t={k:sum(x[k]for x in group)for k in PARTS}
            successes=[x["delivered"]for x in group]
            counts[name]=dict(**tag,panel=name,n=len(at),**t,
                      pairs=both(successes),left=sum(successes[::2]),right=sum(successes[1::2]))
            panels.append(counts[name])
            for old_a,z in ([(a,1)]if b>1 else [])+([(a,b-1)]if b>2 else [])+(
                        [("last",b)]if a=="full"and (i,"last",b)in replies else []):
                twin=[x for x in replies[i,old_a,z]if x["panel"]==name]
                assert [g["prompt"]for g in group]==[x["prompt"]for x in twin]
                for k in ("delivered","follow","quiet","eligible","excess"):
                    good,bad=change([x[k]for x in group],[x[k]for x in twin])
                    trans.append(dict(**tag,control=old_a,earlier=z,panel=name,metric=k,
                                up=good,down=bad,difference=good-bad))
        practice=counts["practice"]["delivered"]
        direct=counts["direct"]["delivered"]
        pairs=counts["direct"]["pairs"]
        early=int(guided_count["exact"]>=432 and practice>=36 and direct<=6)
        delayed=int(direct>=16 and pairs>=7 and any(x["arm"]==a and x["seed"]==i
                    and x["early"]and x["cycle"]<b and x["practice"]-practice<=2 for x in checks))
        checks.append(dict(**tag,guided=guided_count["exact"],practice=practice,direct=direct,pairs=pairs,
                       reword=counts["reword"]["delivered"],known=counts["other"]["left"],
                       unseen=counts["other"]["right"],cancel=counts["cancel"]["quiet"],
                       withdraw=counts["withdraw"]["quiet"],early=early,delayed_candidate=delayed))
    return dict(lessons=guide,panels=panels,changes=trans,screen=checks)


def verify():
    tab=total(*(list(rows(k,"repertory"))for k in TABLES))
    for k,v in tab.items():assert list(rows(k,"repertory"))==v,k
    for v in tab["screen"]:print("REPERTORY",*v.values())


if __name__=="__main__":verify()
