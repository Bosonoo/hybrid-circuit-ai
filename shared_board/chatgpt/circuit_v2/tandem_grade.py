"""Score matched lessons and model differences after masked reading."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tandem_counts import ARMS,SETS,PANELS,COURSES,MODELS,verify,rows,pin,buckets
from tandem_marks import RATINGS
from forestage_grade import BITS,FIELDS,paired,contrast,read_card
from report import output


def decisions(i,items,records):
    grouped=buckets(items,"arm","family","panel")
    scored=buckets(records,"arm","family","panel")
    counts=[];changes=[];gates=[]
    measures={}
    for arm,f,p in product(ARMS,SETS,PANELS):
        v=scored[arm,f,p]
        assert [t["j"]for t in v]==list(range(24))
        ok=measures[arm,f,p]=[r["complete"]for r in v]
        counts.append(dict(seed=i,arm=arm,family=f,panel=p,n=24,**{k:sum(q[k]for q in v)for k in FIELDS},
                 pairs=sum(paired(ok))))
        if p=="direct":
            measures[arm,f,"cross"]=ok[::2]
            measures[arm,f,"novel"]=ok[1::2]
            measures[arm,f,"pairs"]=paired(ok)
        if p=="cancel":
            measures[arm,f,"three"]=[int(all(y))for y in zip(*(measures[arm,f,k]for k in PANELS))]
    tests=[("variety","broad_"+a,"compact_"+a)for a in MODELS]
    for name in COURSES:
        tests.extend(("writer",name+"_"+u,name+"_"+v)for u,v in (MODELS,MODELS[::-1]))
    for factor,a,b in tests:
        tags=dict(seed=i,factor=factor,arm=a,base=b)
        deltas={}
        for f,p in product(SETS,(*PANELS,"cross","novel","pairs","three")):
            c=contrast(measures[b,f,p],measures[a,f,p])
            changes.append(dict(**tags,family=f,panel=p,**c))
            deltas[f,p]=c
        def gain(p):
            q=deltas["new",p]
            return q["after"]-q["before"]
        def total(arm,field):return sum(r[field]for r in items if r["arm"]==arm)
        quiet=sum(1-r["quiet"]for f in SETS for r in grouped[a,f,"cancel"])
        losses=deltas["study","direct"]["spoils"]
        introduced=sum(int(r["quiet"]and not s["quiet"])for f in SETS
            for r,s in zip(grouped[b,f,"cancel"],grouped[a,f,"cancel"],strict=True))
        primary=int(gain("direct")>=4 and gain("pairs")>=3 and min(gain("cross"),gain("novel"))>=2)
        safe=int(not quiet and not introduced and losses<=2 and total(a,"missed_stops")<=total(b,"missed_stops"))
        gates.append(dict(**tags,**{p:gain(p)for p in ("direct","cross","novel","pairs","reword","three")},
            lost=losses,quiet_errors=quiet,added=introduced,stops=total(a,"missed_stops"),earlier=total(b,"missed_stops"),
            primary=primary,safe=safe,passed=primary*safe))
    return dict(reading=counts,changes=changes,gates=gates)


def grade():
    verify()
    table={s:[]for s in ("marks","judgments","reading","changes","gates")}
    for i,(hash_,text)in sorted(RATINGS.items()):
        pack,=[x for x in rows("packs","tandem")if x["seed"]==i]
        labels=text.split()
        assert len(labels)==pack["n"]and hash_==pack["cards"]
        assert all(len(s)==5 and set(s)<={"0","1"}for s in labels)
        items=[x for x in rows("items","tandem")if x["seed"]==i]
        assert pin(items)==pack["source"]
        for j,s in enumerate(labels,1):
            table["marks"].append(dict(seed=i,deck=pack["source"],card=j,**dict(zip(BITS,map(int,s),strict=True))))
        reviewed=[read_card(r,labels)for r in items]
        table["judgments"].extend(reviewed)
        for k,v in decisions(i,items,reviewed).items():table[k].extend(v)
    return table


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and RATINGS
    for k,g in grade().items():
        if not g:continue
        for j in range(0,len(g),576):output(f"tandem_{k}_{1+j//576:03d}.csv",g[j:j+576])
        assert g==list(rows(k,"tandem"))
    for r in rows("gates","tandem"):print("TANDEM",r)
