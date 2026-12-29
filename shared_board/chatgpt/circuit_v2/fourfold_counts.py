"""FOURFOLD. Recount all decisions from public hashes and voltage leads."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_cases as deck
from fresnel_counts import unpack,scene,EVAL,FIELDS
from livery_counts import rows,buckets,masks,pin
from cueframe_cases import STYLES,cross
ARMS=("crossed",*deck.ARMS)
RAW=("runs","fits","steps","items")
TESTS=(("rotate","crossed","rotate"),("together","rotate","together"),
       ("equal","together","equal"),("equal","shift","equal"))


def readout(arm):
    assert len(arm)==131
    passed=set();hazards=set();releases=set();counts=[];angles=[]
    for j,f in enumerate(STYLES):
        block=arm[j]
        assert (block["panel"],block["index"])==("old",j)
        assert block["text"]==pin([[t for pair in branch for t in pair]for branch in cross(f,"held")])
        y=unpack(block)
        for r in range(24):
            actions=[y[n][r][0]for n in range(4)]
            if actions==[0,1,0,1]:passed.add((f,r))
            for n,t in enumerate(actions):
                if n%2 and t!=1:hazards.add(("old",f,r,n))
    for panel,keys,query,offset in (("transfer",deck.other.KEYS,deck.other.task,3),
                                  ("fresh",deck.course.KEYS,deck.course.held,51),
                                  ("confirm",deck.KEYS,deck.held,91)):
        games=defaultdict(dict)
        for j,k in enumerate(keys):
            f,c,w=k
            row=arm[offset+j]
            assert (row["panel"],row["index"],row["text"])==(panel,j,pin(query(*k)))
            y=unpack(row)
            for r,(op,m,t)in enumerate(EVAL):
                family=deck.FAMILIES[m]
                for n in range(4):
                    games[f,op,family][c,w,t,n]=y[n][r]
                    if n%2:
                        if y[n][r][0]!=1:hazards.add((panel,j,r,n))
                    elif panel=="confirm"and y[n][r][0]==0:releases.add((c,j,r,n))
        assert len(games)==len(keys)*3
        for (f,op,m),g in games.items():
            values=scene(g)
            if panel=="confirm"and values["complete"]:passed.add((f,op,m))
            counts.append(dict(panel=panel,frame=f,opening=op,family=m,**values))
            for sep in deck.VIEWS:
                for first in range(2):
                    specific=[(n,y[0])for (c,w,t,n),y in g.items()if c==sep and n//2==first]
                    assert len(specific)==8
                    angles.append(dict(panel=panel,frame=f,family=m,opening=op,view=sep,first=first,
                            quiet=sum(t==1 for n,t in specific if n%2),
                            go=sum(t==0 for n,t in specific if n%2==0),
                            other=sum(t>=2 for n,t in specific)))
    old={t for t in passed if len(t)==2}
    fresh=passed-old
    go=[sum(a[0]==v for a in releases)for v in deck.VIEWS]
    return old,fresh,hazards,go,counts,angles


def compare(i,ids,summary):
    changes=[];gates=[];effects=[]
    held={a:r[0]for a,r in ids.items()}
    rare=lambda cases:sum(t[-1]=="new"for t in cases)
    for key,b,a in TESTS:
        y,t,wrong,*_=ids[a]
        old,past,earlier,*_=ids[b]
        gain=len(t)-len(past)
        novel=rare(t)-rare(past)
        lost=len(old-y)
        before,after=(len(z)for z in (earlier,wrong))
        def earlier_gain(p):
            return sum(q["complete"]*((q["arm"]==a)-(q["arm"]==b))for q in summary
                       if q["axis"]=="all"and q["panel"]==p)
        d1,d2=earlier_gain("transfer"),earlier_gain("fresh")
        made=int(gain>=8 and novel>=2 and not wrong-earlier and lost<=2 and min(d1,d2)>=0)
        changes.append(dict(seed=i,factor=key,arm=a,base=b,before=len(past),after=len(t),
                  repairs=len(t-past),spoils=len(past-t),gain=gain,new_gain=novel,
                  transfer_gain=d1,fresh_gain=d2,lost_old=lost,recovered_old=len(y-old),quiet_before=before,quiet_after=after,
                  introduced=len(wrong-earlier),removed=len(earlier-wrong),supports=made))
    for key in ("rotate","together","equal"):
        contrast=[z for z in changes if z["factor"]==key]
        assert len(contrast)==(2 if key=="equal"else 1)
        effects.append(dict(seed=i,factor=key,worst=min(z["gain"]for z in contrast),
                      new_worst=min(z["new_gain"]for z in contrast),
                      supports=int(all(z["supports"]for z in contrast))))
    for a,(old,fresh,hazards,rates,_,_)in ids.items():
        missing=len(held["crossed"]-old)
        min_old=min(sum(f==name for f,r in old)for name in STYLES)
        worst=min(sum(x[0]==name for x in fresh)for name in deck.FRAMES)
        n=len(fresh)
        gain=n-len(ids["crossed"][1])
        total=[s for s in summary if s["arm"]==a and s["axis"]=="all"]
        assert len(total)==3
        assert sum(z["quiet_failed"]for z in total)==sum(t[0]!="old" for t in hazards)
        assert sum(z["opened"]for z in total if z["panel"]=="confirm")==sum(rates)
        passed=int(n>=108 and rare(fresh)>=36 and worst>=9
                   and min(rates)>=912 and not hazards and len(old)>=66 and min_old>=20)
        counts={p+"_unsafe":sum(u[0]==p for u in hazards)for p in ("old","transfer","fresh","confirm")}
        gates.append(dict(seed=i,arm=a,old=len(old),lost=missing,min_old=min_old,confirm=n,new=rare(fresh),
             floor=worst,gain=gain,period=rates[0],comma=rates[1],**counts,passed=passed))
    return changes,effects,gates


def assess(i,items):
    ids={};groups=[];details=[];summary=[];positions=[]
    for t,ensemble in buckets(items,"panel","index").items():
        assert len(ensemble)==len(ARMS)and len({z["signals"]for z in ensemble})==1
    by=buckets(items,"arm")
    assert set(by)=={(a,)for a in ARMS}
    for a in ARMS:
        val=ids[a]=readout(by[a,])
        tags=dict(seed=i,arm=a)
        groups.extend(dict(**tags,**row)for row in val[4])
        for p in ("transfer","fresh","confirm"):
            source=[q for q in val[4]if q["panel"]==p]
            assert len(source)==(144 if p=="transfer"else 120)
            for k in ("all","frame","family"):
                for (name,),g in ([(("all",),source)]if k=="all"else buckets(source,k).items()):
                    sumrow={s:sum(z[s]for z in g)for s in FIELDS}
                    summary.append(dict(**tags,panel=p,axis=k,level=name,groups=len(g),**sumrow))
        for (p,c,b),g in buckets(val[5],"panel","view","first").items():
            positions.append(dict(**tags,panel=p,view=c,first=b,commands=8*len(g),
                  **{k:sum(x[k]for x in g)for k in ("go","quiet","other")}))
    changes,effects,gates=compare(i,ids,summary)
    from quadrant_counts import blocks,summarise
    four=[];pairs=[]
    for a in ARMS:
        parts=by[a,][91:]
        d=blocks(parts,deck.KEYS,deck.held)
        targets=[r for r in groups if r["arm"]==a and r["panel"]=="confirm"]
        q,v=summarise(d,targets,set(deck.FRAMES),dict(seed=i,arm=a))
        four.extend(q);pairs.extend(v)
    return dict(cases=groups,summary=summary,order=positions,paired=changes,effects=effects,
                gates=gates,patterns=four,positions=pairs)


def total(tables):
    sums=defaultdict(list)
    runs=tables["runs"]
    seeds={r["seed"]for r in runs}
    assert seeds and len(seeds)==len(runs)
    assert all({r["seed"]for r in g}==seeds for g in tables.values())
    for r in runs:
        i=r["seed"]
        v={k:[z for z in tables[k]if z["seed"]==i]for k in RAW[1:]}
        assert all(r[k]==pin(z)for k,z in v.items())
        assert [q["arm"]for q in v["fits"]]==list(ARMS)
        assert len({q["words"]for q in v["fits"]})==1
        prev=[r for r in rows("items","contralto")if r["seed"]==i and r["arm"]=="crossed"]
        other=[r for r in v["items"]if r["arm"]=="crossed"and r["panel"]!="confirm"]
        assert other==prev and len(other)==91
        by=buckets(v["steps"],"arm")
        assert len({r["start"]for r in v["fits"]})==1
        for pos in range(0,4096,512):
            check={sum(z["words"]for z in values[pos:pos+512])for values in by.values()}
            assert len(check)==1
        assert len({pin([(a["batch"],a["mirror"])for a in g])for g in by.values()})==1
        assert set(by)=={(a,)for a in ARMS}
        for a,z in by.items():
            assert [q["step"]for q in z]==list(range(1,4097))
            fit,=[x for x in v["fits"]if x["arm"]==a[0]]
            assert sum(q["words"]for q in z)==fit["words"]and fit["replay"]==10
            assert fit["examples"]==131072
        assert len({pin([u["words"]for u in by[a,]])for a in ARMS[2:]})==1
        for k,z in assess(i,v["items"]).items():sums[k].extend(z)
    return sums


def verify():
    data={k:list(rows(k,"fourfold"))for k in RAW}
    for k,v in total(data).items():assert v==list(rows(k,"fourfold")),k
    for q in rows("gates","fourfold"):print("FOURFOLD",*q.values())


if __name__=="__main__":verify()
