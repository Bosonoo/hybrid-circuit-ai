"""WINDROSE. Public recount includes direction cuts, exposure and changed timing."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_counts as fc
from fourfold_counts import rows,buckets,pin,deck,STYLES,unpack
ARMS=("crossed","positive","signed","clock","turn")
RAW=(*fc.RAW,"probes")
TESTS=tuple((a,b,a)for a in ("signed","turn")for b in ("crossed","positive","clock")if not(a=="signed"and b=="clock"))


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
    for key in ("signed","turn"):
        contrast=[z for z in changes if z["factor"]==key]
        assert len(contrast)==(3 if key=="turn"else 2)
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


def interventions(i,source,items):
    index={(r["arm"],r["panel"],r["index"]):r for r in items if r["arm"]!="crossed"}
    assert len(source)==len(index)==4*131 and len({(g["arm"],g["panel"],g["index"])for g in source})==len(index)
    out=[]
    for (a,p),g in buckets(source,"arm","panel").items():
        tags=dict(seed=i,arm=a,panel=p)
        original=[];labels=[]
        altered={"cut":[],"pause":[]}
        for r in g:
            x=index[a,p,r["index"]]
            assert x["text"]==r["text"] and x["signals"]==r["signals"]
            assert 0<=r["negative"]<=r["n"] and 0<=r["opposite"]<=r["n"]
            if a!="signed":assert r["negative"]==0
            if a not in ("clock","turn"):assert r["opposite"]==0
            y=unpack(x)
            for n,group in enumerate(y):
                original.extend(u[0]for u in group)
                labels.extend([n%2]*len(group))
                for k,v in altered.items():
                    seq=r[f"{k}{n}"]
                    assert seq[0]=="v"and len(seq)==len(group)+1
                    v.extend(map(int,seq[1:]))
        for why,variant in altered.items():
            assert all(v in range(4)for v in variant)
            assert len(labels)==len(original)==len(variant)
            points=list(zip(labels,original,variant,strict=True))
            out.append(dict(**tags,probe=why,contacts=sum(r["n"]for r in g),negative=sum(r["negative"]for r in g),
                   opposite=sum(r["opposite"]for r in g),messages=len(points),changed=sum(b!=c for y,b,c in points),
                   fixed=sum(y!=b and y==c for y,b,c in points),spoiled=sum(y==b and y!=c for y,b,c in points),
                   before=sum(y==1 and b!=1 for y,b,c in points),after=sum(y==1 and c!=1 for y,b,c in points),
                   new=sum(y==b==1 and c!=1 for y,b,c in points)))
    return out


def total(t):
    with patch.multiple(fc,ARMS=ARMS,compare=compare):
        out=fc.total({k:t[k]for k in fc.RAW})
    out["interventions"]=[]
    assert {r["seed"]for r in t["probes"]}=={r["seed"]for r in t["runs"]}
    for r in t["runs"]:
        i=r["seed"]
        q={k:[v for v in t[k]if v["seed"]==i]for k in RAW[1:]}
        assert r["probes"]==pin(q["probes"])
        assert len({z["signals"]for z in q["fits"]})==1
        assert [z["parameters"]for z in q["fits"]]==[7047,7097,7097,7049,7097]
        batches=buckets(q["steps"],"arm")
        assert len({pin([v["words"]for v in s])for s in batches.values()})==1
        baseline=[x for x in rows("items","fourfold")if x["seed"]==i and x["arm"]=="crossed"]
        assert [x for x in q["items"]if x["arm"]=="crossed"]==baseline and len(baseline)==131
        out["interventions"].extend(interventions(i,q["probes"],q["items"]))
    return out


def verify():
    data={k:list(rows(k,"windrose"))for k in RAW}
    for k,v in total(data).items():assert v==list(rows(k,"windrose")),k
    for q in rows("gates","windrose"):print("WINDROSE",*q.values())


if __name__=="__main__":verify()
