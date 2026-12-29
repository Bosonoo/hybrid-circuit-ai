"""BACKLOT. Compare each breadth with itself over time, then both at equal exposure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from backlot_counts import verify,rows,buckets,pin,ARMS,oldmarks
from forestage_grade import FAMILIES,BITS,FIELDS,read_card,paired,contrast,derived,decide,NEW
from backlot_marks import RATINGS
from report import output


def unmask(pack,linked,marked):
    i=pack["seed"]
    digest,data=marked
    labels=data.split()
    assert len(labels)==pack["n"]and digest==pack["cards"]
    assert all(len(s)==5 and set(s)<={"0","1"} for s in labels)
    assert pin(linked)==pack["source"]
    lookup,conflicts=oldmarks(i)
    assert pack["conflicts"]==len(conflicts&{r["signature"]for r in linked})
    same={}
    for r in linked:
        if r["card"]>pack["n"]:
            s=lookup[r["signature"]]
            assert same.setdefault(r["card"],s)==s
        elif r["card"]:assert r["signature"]not in lookup
    assert sorted(same)==list(range(pack["n"]+1,pack["full"]+1))
    return labels+[same[k]for k in sorted(same)]


def grade():
    verify()
    table=dict(marks=[],judgments=[],reading=[],gains=[],gate=[],repeat=[],interaction=[])
    for i,marked in sorted(RATINGS.items()):
        source=[r for r in rows("stories","backlot")if r["seed"]==i]
        pack,=[r for r in rows("packs","backlot")if r["seed"]==i]
        labels=unmask(pack,source,marked)
        for j,s in enumerate(labels,1):
            table["marks"].append(dict(seed=i,deck=pack["source"],fresh=int(j<=pack["n"]),card=j,
                **dict(zip(BITS,map(int,s),strict=True))))
        cases=[read_card(r,labels)for r in source]
        table["judgments"].extend(cases)
        groups=buckets(cases,"arm","family","panel")
        scores={}
        for arm in ARMS:
            values={}
            for f,keys in FAMILIES.items():
                n=12 if f=="previous"else 24
                for p in keys:
                    g=groups[arm,f,p]
                    assert [r["j"]for r in g]==list(range(n))
                    full=[r["complete"]for r in g]
                    values[f,p]=full
                    table["reading"].append(dict(seed=i,arm=arm,family=f,panel=p,n=n,
                        **{k:sum(v[k]for v in g)for k in FIELDS},pairs=sum(paired(full))))
            for key,v in derived({p:values["new",p]for p in NEW}).items():
                assert ("new",key)not in values
                values["new",key]=v
            scores[arm]=values
        x,y=(scores[a]for a in ARMS)
        changes={k:contrast(v,y[k])for k,v in x.items()}
        for (f,p),r in changes.items():table["gains"].append(dict(seed=i,family=f,panel=p,**r))
        scope,=[r for r in rows("safety","backlot")if r["seed"]==i and r["arm"]=="broad"]
        spoiled=max(r["spoils"]for r in rows("retained","backlot")if r["seed"]==i and r["arm"]=="broad")
        shared=buckets(source,"arm")
        lost=unfinished=0
        for a,b in zip(*(shared[k,]for k in ARMS),strict=True):
            assert a["prompt"]==b["prompt"]and a["panel"]==b["panel"]and a["j"]==b["j"]
            if a["panel"]in ("cancel","impossible"):lost+=int(a["quiet"]and not b["quiet"])
            unfinished+=int(not b["ended"])
        rule=decide(i,changes,scope,spoiled,lost,unfinished)
        reduced={}
        earlier=buckets([r for r in rows("judgments","forestage")if r["seed"]==i],"arm","family","panel")
        for a in ARMS:
            old={}
            for f,panels in FAMILIES.items():
                for p in panels:
                    g=earlier[a,f,p]
                    assert [r["j"]for r in g]==list(range(len(g)))
                    old[f,p]=[r["complete"]for r in g]
            for k,v in derived({p:old["new",p]for p in NEW}).items():old["new",k]=v
            assert set(old)==set(scores[a])
            reduced[a]={}
            for (f,p),before in old.items():
                z=contrast(before,scores[a][f,p])
                table["repeat"].append(dict(seed=i,arm=a,family=f,panel=p,**z))
                reduced[a][f,p]=z["after"]-z["before"]
        for f,p in changes:
            left,right=[reduced[a][f,p]for a in ARMS]
            table["interaction"].append(dict(seed=i,family=f,panel=p,compact=left,broad=right,difference=right-left))
        rr=reduced["broad"]
        progress=int(rr["new","direct"]>=4 and rr["new","pairs"]>=3)
        rule.update(improved=progress,accepted=progress*rule["passed"])
        table["gate"].append(rule)
    return table


if __name__=="__main__":
    assert RATINGS and not sys.flags.optimize
    for key,group in grade().items():
        for j in range(0,len(group),432):output(f"backlot_{key}_{j//432+1:03d}.csv",group[j:j+432])
        assert group==list(rows(key,"backlot"))
    for v in rows("gate","backlot"):print("BACKLOT",v)
