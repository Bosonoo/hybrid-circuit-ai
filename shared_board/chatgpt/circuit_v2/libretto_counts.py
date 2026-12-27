"""LIBRETTO. Recount per-view estimates, grouped by the original 24 accounts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from libretto_cases import cases,ARMS,GROUPS,VIEWS,pin
from loom_counts import rows,buckets
CODE="libretto"
RAW=("runs","observer","items")


def totals(table):
    data=buckets(table["items"],"seed","arm","view","labels")
    observ=buckets(table["observer"],"seed","arm","view","labels")
    assert set(data)==set(observ)and len(data)==len(table["runs"])*12
    initial={(v["seed"],v["arm"]):v for ds in ("promptbook","stagecall")for v in rows("runs",ds)}
    archived={(z["seed"],z["arm"],z["j"],z["branch"]):z for ds in ("promptbook","stagecall")for z in rows("items",ds)}
    assert len({z["scripts"]for z in table["runs"]})==1
    summary=[]
    assessment=[]
    for record in table["runs"]:
        i,a=record["seed"],record["arm"]
        ref=initial[i,a]
        assert ref["model"]==record["frozen"]and ref["exam"]==record["source"]
        assert record["tests"]==pin(cases())and record["n"]==2240 and record["error"]<20000
        assert record["classes"]==36 and record["batch"]==32 and a in ARMS
        results={}
        for view in VIEWS:
            for which in ("signal","sham"):
                who=i,a,view,which
                values=data[who]
                fit,=observ[who]
                assert fit["design"]==observ[i,a,view,"signal"][0]["design"]
                assert 0<=fit["practice_full"]<=fit["practice_given"]<=2240
                assert fit["width"]==dict(words=285,halves=570,pieces=640).get(view,128)
                assert [q["j"]for q in values]==list(range(264))
                assert pin([{k:v for k,v in q.items()if k in ("j","pick","conditional","gap")}for q in values])==fit["items"]
                for group in GROUPS:
                    right=[]
                    free=[]
                    full=[]
                    spoken=[]
                    for r,(j,branch,task,line,label)in zip(values,cases(),strict=True):
                        if task!=group:continue
                        assert -1<=r["pick"]<36 and -1<=r["conditional"]<3
                        full.append(int(r["pick"]==label))
                        right.append(int(r["conditional"]==label%3))
                        assert (r["gap"]==0 or (r["gap"]>0)==bool(right[-1]))and full[-1]<=right[-1]
                        if task!="lesson":
                            other=archived[i,a,j,branch]
                            assert other["target"]==label%3
                            free.append(other["problem"])
                            spoken.append(other["strict"])
                    length=2 if group=="change"else 3
                    assert len(right)==24*length
                    def complete(v):return sum(all(v[p:p+length])for p in range(0,len(v),length))
                    correct=complete(right)
                    if view=="words"and group=="change":assert correct==0
                    stats=dict(seed=i,arm=a,view=view,labels=which,panel=group,n=len(right),
                           all_classes=sum(full),given=sum(right),groups=correct,open_groups=complete(full),
                           free=sum(free),strict=sum(spoken),spoken=len(free),consistent=complete(free),
                           available_missed=sum(x*(1-y)for x,y in zip(right,free)),
                           expressed_without=sum((1-x)*y for x,y in zip(right,free)))
                    results[view,which,group]=stats
                    summary.append(stats)
        for view in VIEWS:
            def count(d,w="signal",s=view,k="given"):return results[s,w,d][k]
            old,other=(count(g)for g in ("cue","fresh"))
            base,diff=(count(g,"sham")for g in ("cue","fresh"))
            pairs=count("change",k="groups")
            safe=(old>=48 and other>=48 and pairs>=4 and old-base>=12 and other-diff>=12)
            better=all(count(g,s="words")>=count(g)+12 for g in ("cue","fresh"))
            assessment.append(dict(seed=i,arm=a,view=view,lesson=count("lesson"),cue=old,fresh=other,
              change=count("change"),pairs=pairs,gain1=old-base,gain2=other-diff,
              evidence=int(safe),lexical=int(better)))
    return dict(summary=summary,decision=assessment)


def verify():
    result=totals({k:list(rows(k,CODE))for k in RAW})
    for k,seq in result.items():assert list(rows(k,CODE))==seq
    print("LIBRETTO",len(result["decision"]),"comparisons",len(result["summary"]),"score rows")
    return result


if __name__=="__main__":verify()
