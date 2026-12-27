"""WAYFARER. Separate the six brief rephrasings from the two longer questions.
The registered 'novel' measure is their sum. Keep original metrics unchanged.
"""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_wayfarer_public import table,check
import report

GROUPS=dict(usual=(0,),brief=tuple(range(1,7)),long=(7,8),novel=tuple(range(1,9)),all=tuple(range(9)))


def derive():
    records=defaultdict(dict)
    for q in table("responses"):
        key=q["seed"],q["arm"]
        point=q["form"],q["j"]
        assert point not in records[key]
        records[key][point]=q
    earlier={(v["seed"],v["arm"]):v for v in table("conclusions")}
    assert earlier.keys()==records.keys()
    by,delta=defaultdict(dict),[]
    flags=defaultdict(dict)
    for key,block in sorted(records.items()):
        assert set(block)=={(g,j)for g in range(9)for j in range(114)}
        for name,qs in GROUPS.items():
            v=[[block[g,j]["complete"]for j in range(114)]for g in qs]
            assert set(x for r in v for x in r)<={0,1}
            bits=sum(v,[])
            flags[key][name]=bits
            by[key][name]=dict(seed=key[0],arm=key[1],panel=name,n=len(bits),right=sum(bits),
                         common=sum(all(p)for p in zip(*v,strict=True)),
                         worst=min(map(sum,v)),best=max(map(sum,v)),
                         raw=sum(block[g,j]["raw"]for g in qs for j in range(114)),
                         stop=sum(block[g,j]["ended"]for g in qs for j in range(114)))
        group=by[key]
        assert group["novel"]["right"]==earlier[key]["novel"]==group["brief"]["right"]+group["long"]["right"]
        assert group["long"]["n"]==228 and group["brief"]["n"]==684
    for i in (1,2,3):
        for a,b in (("anchor","combined"),("single","varied"),("single","anchor"),("varied","combined")):
            if (i,a)not in by or (i,b)not in by:continue
            for g in GROUPS:
                x,y=flags[i,a][g],flags[i,b][g]
                both=sum(v*w for v,w in zip(x,y,strict=True))
                delta.append(dict(seed=i,base=a,candidate=b,panel=g,n=len(x),before=sum(x),after=sum(y),
                       repair=sum(y)-both,spoil=sum(x)-both,both=both,gain=sum(y)-sum(x)))
    return dict(lengths=[r for q in by.values()for r in q.values()],difference=delta)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]in (["write"],["test"])
    check()
    for k,v in derive().items():
        if sys.argv[1]=="write":report.output("wayfarer_"+k+"_001.csv",v)
        assert v==list(table(k))
    print("WAYFARER disjoint denominators checked")
