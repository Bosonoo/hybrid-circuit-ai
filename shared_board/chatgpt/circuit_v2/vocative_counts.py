"""VOCATIVE public recount. Opposite clauses, lost quiet turns and sensitivity to opening phrases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cueframe_cases as old
import dialect_cases as deck
from livery_counts import buckets,rows,comparison,score,decoded,pin

RAW=("runs","fits","steps","practice","items","phrases")
ARMS=("sweep","input","middle","late")
STATES=(1024,4096)


def added(before,after):
    assert len(before)==len(after)
    assert [x["messages"]for x in before]==[x["messages"]for x in after]
    return sum((a[v+"_quiet"]&~b[v+"_quiet"]).bit_count()for a,b in zip(before,after,strict=True)
               for v in ("last_wait","first_wait"))


def recover(before,after):
    changes=[comparison(x,y)for x,y in zip(before,after,strict=True)]
    return dict(new_stop_error=added(before,after),fixed_stop_error=added(after,before),
                **{k:sum(v[k]for v in changes)for k in changes[0]})


def phrases(i,block):
    marks=deck.manifest()
    by=buckets(block,"arm","frame","separator")
    assert len(block)==len(deck.KEYS)*len(ARMS)
    result=[]
    for arm in ARMS:
        sample=[v for v in block if v["arm"]==arm]
        assert [(v["frame"],v["separator"],v["pair"])for v in sample]==list(deck.KEYS)
        assert [v["messages"]for v in sample]==marks
        for frame in deck.FRAMES:
            for sep in deck.SEPS:
                sel=by[arm,frame,sep]
                assert len(sel)==6
                result.append(dict(seed=i,arm=arm,frame=frame,separator=sep,
                          **score(sel),**recover(by["sweep",frame,sep],sel)))
    return result


def assess(i,z):
    course=old.manifest(i)
    practice=buckets(z["practice"],"step","arm")
    cases=buckets(z["items"],"step","arm","scenario")
    assert len(z["practice"])==len(STATES)*len(ARMS)*1024
    assert len(z["items"])==len(STATES)*len(ARMS)*12
    for panel in old.CROSS[1:]:
        assert len(course[panel])==72
    table=[];gates=[];test=phrases(i,z["phrases"])
    for step in STATES:
        for arm in ARMS:
            p=practice[step,arm]
            assert [q["messages"]for q in p]==[r["messages"]for r in course["practice"]]
            assert [q["j"]for q in p]==list(range(1024))
            assert all(0<=x[v]<4 for x in p for v in ("a","b","c","d"))
            learned=sum([r[k]for k in ("a","b","c","d")]==[0,1,0,1]for r in p)
            for panel in old.CROSS[1:]:
                sample=cases[step,arm,panel]
                assert [x["family"]for x in sample]==list(old.STYLES)
                for row in sample:
                    assert row["messages"]==pin([x["messages"]for x in course[panel]if x["family"]==row["family"]])
                for j,name in enumerate((*old.STYLES,"all")):
                    s=slice(j,j+1)if name!="all"else slice(None)
                    result=score(sample[s])
                    change=recover(cases[step,"sweep",panel][s],sample[s])
                    table.append(dict(seed=i,arm=arm,step=step,practice=learned,scenario=panel,
                                      family=name,**result,**change))
        baseline={r["arm"]:r for r in table if r["step"]==step and r["scenario"]=="held"and r["family"]=="all"}
        assert len(baseline)==4
        for arm in ARMS:
            s=baseline[arm]
            turns=[r for r in table if r["step"]==step and r["arm"]==arm and r["scenario"]=="held"]
            u,=[r for r in turns if r["family"]=="choice"]
            gain=s["specific"]-max(baseline[a]["specific"]for a in ("sweep","input"))
            lost=sum(r["specific_loss"]for r in turns if r["family"]in ("time","speaker"))
            known=int(gain>=12 and u["specific"]>=8 and u["both"]>=12 and lost<=2 and not s["new_stop_error"])
            v=[r for r in test if r["arm"]==arm and r["separator"]=="period"and r["frame"]in ("keep","retain")]
            assert len(v)==2
            fresh=min(r["specific"]for r in v)if step==4096 else -1
            new=sum(r["new_stop_error"]for r in v)if step==4096 else -1
            allnew=sum(r["new_stop_error"]for r in test if r["arm"]==arm)if step==4096 else -1
            gates.append(dict(seed=i,step=step,arm=arm,practice=s["practice"],held=s["specific"],
               gain=gain,choice=u["specific"],ordering=u["both"],lost=lost,failed=s["failed_stop"],
               introduced=s["new_stop_error"],narrow=known,minimum=fresh,novel_errors=new,all_errors=allnew,
               eligible=int(known and fresh>=72 and not new and not allnew)))
    return table,gates,test


def total(inputs):
    result={k:[]for k in ("summary","gates","ranking")}
    index={k:buckets(inputs[k],"seed")for k in RAW[1:]}
    seeds=[r["seed"]for r in inputs["runs"]]
    assert seeds and len(set(seeds))==len(seeds)and all(set(d)=={(i,)for i in seeds}for d in index.values())
    for row in inputs["runs"]:
        i=row["seed"]
        z={k:v[i,]for k,v in index.items()}
        for k,values in z.items():assert pin(values)==row[k],k
        assert row["deck"]==pin(old.manifest(i))and row["extra"]==pin(deck.manifest())
        assert row["batches"]==256 and row["queries"]==13824 and row["maxerror"]<=2000000
        assert [u["arm"]for u in z["fits"]]==list(ARMS)
        assert len({u["origin"]for u in z["fits"]})==1
        steps=buckets(z["steps"],"arm")
        for r in z["fits"]:
            curve=steps[r["arm"],]
            assert r["n"]==7047 and r["replay"]==10 and r["updates"]==4096
            assert len(curve)==32 and [x["step"]for x in curve]==list(range(128,4097,128))
            assert all(0<=x["correct"]<=4096 and 0<=x["groups"]<=1024 for x in curve)
            assert curve[7]["model"]==r["first"]and curve[-1]["model"]==r["last"]
            assert sum(v["words"]for v in curve)==r["words"]
        assert len({pin([x["exposure"]for x in curve])for curve in steps.values()})==1
        for k,group in zip(result,assess(i,z),strict=True):result[k].extend(group)
    return result


def verify():
    tally=total({k:list(rows(k,"vocative"))for k in RAW})
    for k,q in tally.items():assert list(rows(k,"vocative"))==q,k
    for v in tally["gates"]:print("VOCATIVE",*v.values())


if __name__=="__main__":verify()
