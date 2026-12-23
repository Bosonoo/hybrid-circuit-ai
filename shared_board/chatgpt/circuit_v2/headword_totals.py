"""HEADWORD. Independent recount of 16 conditions on matched questions."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headword_cases as c


def correct(r,k):
    if k=="joint":return int(correct(r,"person")and correct(r,"device"))
    return int(r[k]==r[k+"_win"])


def effects(t,i,a):
    base=dict(seed=i,arm=a)
    rows=[z for z in t["items"]if (z["seed"],z["arm"])==(i,a)]
    idx={(z["j"],z["bits"],z["d"]):z for z in rows}
    assert len(rows)==len(idx)==640
    sent=c.examples(i)
    for j in range(10):
        for k,(_,y)in enumerate(c.panel(sent,j)):
            r=idx[j,k//4,k%4]
            assert all(y[key]==r[key]for key in y)
            for field,n in zip(c.HEADS,(12,12,12,7),strict=True):
                assert 0<=r[field+"_win"]<n and 0<=r[field+"_prob"]<=1.
                if field in ("person","device"):
                    gap=r[field+"_gap"]
                    assert math.isfinite(gap)and (not correct(r,field)or gap>=0)
    tests=(*c.HEADS,"joint")
    def group(f):
        return [idx[j,f,d]for j in range(10)for d in range(4)]
    results={}
    for f in range(16):
        part=group(f)
        score={k:sum(correct(r,k)for r in part)for k in tests}
        for k,x in (("person",1),("device",3)):
            pairs=[(part[u],part[u^x])for u in range(0,40,2)]
            assert all(r[k]!=s[k]for r,s in pairs)
            score[k+"_both"]=sum(correct(r,k)*correct(s,k)for r,s in pairs)
            score[k+"_pref"]=sum(min(r[k+"_gap"],s[k+"_gap"])>.0001 for r,s in pairs)
        score["groups"]=sum(all(correct(r,"joint")for r in part[j:j+4])for j in range(0,40,4))
        results[f]=score
        t["totals"].append(dict(**base,bits=f,**score))
    drops={}
    for n,name in enumerate(c.FACTORS):
        bit=1<<n
        pairs=[(r,s)for f in range(16)if not f&bit for r,s in zip(group(f),group(f|bit),strict=True)]
        assert len(pairs)==320
        for k in tests:
            up=sum((1-correct(r,k))*correct(s,k)for r,s in pairs)
            down=sum(correct(r,k)*(1-correct(s,k))for r,s in pairs)
            diff=0 if k=="joint"else round(sum(s[k+"_prob"]-r[k+"_prob"]for r,s in pairs)/len(pairs),8)
            start=results[0][k]-results[bit][k]
            end=results[15^bit][k]-results[15][k]
            drops[name,k]=down-up
            t["effects"].append(dict(**base,factor=name,head=k,paired=len(pairs),
                gain=up,loss=down,net=down-up,mean_shift=diff,single=start,last=end,
                substantial=int(min(start,end)>=8)))
    first=results[0]
    t["decision"].append(dict(**base,
         practice_name=int(first["person"]>=32 and first["person_both"]>=14),
         practice_device=int(first["device"]>=32 and first["device_both"]>=14),
         problem_lead=drops["problem","device"]-drops["request","device"]))
