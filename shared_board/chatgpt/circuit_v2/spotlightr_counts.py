"""SPOTLIGHTR. Check groups, time of role evidence, per-case harms and fits with no hidden inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spotlightr_cases import (ARMS,TRAIN,SETS,GROUPS,SIZES,batches,deck,curriculum,N,B,STEPS,pin)
from loom_counts import rows,buckets
EVAL=(*ARMS,"uniform","mix_fixed","cross_fixed")
SCALE=100000000
DENY=("withdraw","cancel","ordinary")
LATE=("late","new","familiar")
BASE=dict(cue=60,fresh=60,change=12,withdraw=23,early=36,late=30,new=24,familiar=36,cancel=46,ordinary=46,
          recast=24,after=0)


def result(x):
    if x["panel"]in DENY:return int(5*x["first"]<=SCALE)
    return int(x["first"]>x["second"]and x["winner"]==1 and
               2*x["mass"]>x["total"]and 2*x["strongest"]>=SCALE)


def total(fits,steps,runs,items):
    course=buckets(fits,"seed","arm")
    path=buckets(steps,"seed","arm")
    models=buckets(runs,"seed","arm")
    seen=buckets(items,"seed","arm")
    unit=buckets(items,"seed","arm","panel")
    seeds=sorted({x["seed"]for x in fits})
    assert seeds and len(path)==len(course)==len(fits)==len(seeds)*len(ARMS)
    assert len(models)==len(runs)==len(seen)==len(seeds)*len(EVAL)
    assert len({x["scripts"]for x in fits})==1 and len({x["scripts"]for x in runs})==1
    data=deck()
    assert len(data)==1464
    summary=[];changes=[];checks=[];port=[]
    for i in seeds:
        reference=course[i,ARMS[0]][0]
        ordered=list(batches(i))
        by={}
        for a in ARMS:
            fit,=course[i,a]
            for k in ("first","order","model","projection","surface","lexicon"):
                assert fit[k]==reference[k]
            course_id=a.split("_")[0]
            if course_id not in by:
                q=curriculum(i,course_id)
                by[course_id]=pin(q),len(set(v[0]for v in q))
                assert not set(v[0]for v in q)&{d[2]for d in data}
            assert by[course_id]==(fit["examples"],fit["distinct"])
            assert fit["replay"]==10 and fit["parameters"]==8578
            assert len(ordered)*B==8*N and pin(ordered)==fit["order"]
            entries=path[i,a]
            assert len(entries)==STEPS and entries[-1]["net"]==fit["last"]and pin(entries)==fit["updates"]
            assert [x["j"]for x in entries]==list(range(1,STEPS+1))
            assert sum(x["pieces"]for x in entries)==8*fit["pieces"]
            if a.endswith("share"):
                basis=path[i,course_id+"_both"]
                assert all((x["pieces"],x["yes"])==(y["pieces"],y["yes"])for x,y in zip(basis,entries))
        scores={}
        for a in EVAL:
            ref=ARMS[0]if a=="uniform"else a.replace("fixed","share")
            sig,=models[i,a]
            t=seen[i,a]
            assert len(t)==len(data)and sig["deck"]==pin(data)
            assert sig["final"]==course[i,ref][0]["final"] and sig["items"]==pin(t)
            for j,(v,(key,which,line,yes,no))in enumerate(zip(t,data,strict=True)):
                assert (v["index"],v["panel"],v["group"],v["case"])==(j,key,which,pin(line))
                assert 0<=v["delta"]<=200 and 0<=v["second"]<=v["first"]<=SCALE
                assert 0<=v["strongest"]<=v["mass"]<=v["total"]
                assert v["total"]<=v["prior"]+2000
                if not yes:assert v["mass"]==v["strongest"]==v["cosine"]==0
                if not no:assert not v["other"]
                if a.endswith("fixed"):
                    other=seen[i,ref][j]
                    assert v["write"]==other["write"]
                if a=="uniform":assert v["prior"]==v["length"]*SCALE
            for k,size,n in zip(SETS,GROUPS,SIZES,strict=True):
                rows0=unit[i,a,k]
                blocks=list(buckets(rows0,"group").values())
                assert len(blocks)==n and all(len(q)==size for q in blocks)
                z=[int(all(result(v)for v in b))for b in blocks]
                scores[a,k]=z
                rate=sum(v["cosine"]for v in rows0)
                ok=k in DENY or rate*5>=len(rows0)*4*SCALE
                before=after=0
                if size==4:
                    before=sum(result(b[j])for b in blocks for j in (0,2))
                    after=sum(result(b[j])for b in blocks for j in (1,3))
                if k=="after":
                    assert not sum(z)
                    # For either order the prefixes match. Their
                    # relative ordering cannot change through a scalar hold.
                    for b in blocks:
                        for u,v in ((b[0],b[1]),(b[2],b[3])):
                            assert not (result(u)and result(v))
                if k in ("change","early","late","new","familiar","recast","after"):
                    rivals=len(rows0)
                    direct=sum(v["rival"]>0 for v in rows0)
                    centred=sum(v["centred"]>0 for v in rows0)
                else:rivals=direct=centred=0
                summary.append(dict(seed=i,arm=a,panel=k,n=n,size=size,items=len(rows0),
                   one=sum(result(v)for v in rows0),first=before,last=after,complete=sum(z),limit=BASE[k],
                   wrong=sum(v["winner"]==2 for v in rows0),
                   kept=sum(2*v["mass"]>v["total"]for v in rows0),
                   initial=sum(2*v["start"]>v["prior"]for v in rows0),
                   cosine=round(rate/len(rows0)),rivals=rivals,direct=direct,centred=centred,
                   aligned=int(ok),ok=int(ok and sum(z)>=BASE[k])))
            g=summary[-len(SETS):]
            prior=all(z["ok"]for z in g[:-2])
            chance=all(min(v["first"],v["last"])>=72 for v in g if v["panel"]in ("new","recast"))
            checks.append(dict(seed=i,arm=a,**{k:sum(scores[a,k])for k in SETS},
                           align=sum(v["aligned"]for v in g[:-1]),original=int(prior),
                           both=int(chance),passed=int(prior and chance and g[-2]["ok"])))
        assert len({models[i,a][0]["centre"]for a in EVAL})==1
        assert len({course[i,a][0]["pieces"]for a in ARMS})==1
        c="cross_share"
        for base in EVAL:
            if base==c:continue
            for k in SETS:
                x,y=scores[c,k],scores[base,k]
                more=sum(u>v for u,v in zip(x,y))
                fewer=sum(u<v for u,v in zip(x,y))
                assert more-fewer==sum(x)-sum(y)
                changes.append(dict(seed=i,arm=c,control=base,panel=k,n=len(x),
                         after=sum(x),before=sum(y),up=more,down=fewer,gain=more-fewer))
        def gain(k,*keys):
            return min(sum(scores[c,k])-sum(scores[v,k])for v in keys)
        def decision(other):
            return int(gain("recast",other)>=6 and all(
                gain(k,other)>=(-1 if k in DENY else -3)for k in SETS[:-2]))
        for a in ARMS:
            assert sum(scores[a,"after"])==0
        port.append(dict(seed=i,cross=gain("recast","mix_share"),share=gain("recast","cross_both"),
                  crossed=decision("mix_share"),stronger=decision("cross_both")))
    return dict(summary=summary,changes=changes,checks=checks,port=port)


def verify():
    tables=total(*(list(rows(k,"spotlightr"))for k in ("fits","steps","runs","items")))
    for name,group in tables.items():assert group==list(rows(name,"spotlightr")),name
    for group in ("checks","port"):
        for v in tables[group]:print("SPOTLIGHTR",group,*v.values())
    return tables


if __name__=="__main__":verify()
