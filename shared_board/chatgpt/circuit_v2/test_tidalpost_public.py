"""Recount TIDALPOST from integer word codes. No checkpoints or prompt text."""
from pathlib import Path
from collections import defaultdict
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

WAYS=("base","normal","leak","chain","clear","modes")
ROLES=("job","tool","effect")
KINDS=("delayed","gru")
PLANS=("familiar","both")


def tally(t):
    by=defaultdict(list)
    for r in t["items"]:
        key=tuple(r[s]for s in ("seed","gate","panel","reps","delay"))
        by[key].append(r)
    summary={}
    def tri(r,k):
        return tuple(r[k+x]for x in ROLES)
    def answer(r,k):
        return tri(r,k)==tri(r,"want")
    for key,items in sorted(by.items()):
        i,a,p,n,d=key
        assert [r["j"]for r in items]==list(range(288))
        group=[items[j:j+3]for j in range(0,288,3)]
        for triple in group:
            assert [r["role"]for r in triple]==[0,1,2]
            b,x,y=triple
            assert tri(b,"want")==tri(x,"other")==tri(y,"other")
            assert tri(b,"other")==tri(x,"want")==tri(y,"want")
        def flags(w):
            return [all(answer(z,w)for z in g)for g in group]
        norm,base=map(flags,("normal","base"))
        for w in WAYS:
            hit=flags(w)
            change,imagined,aside=(sum(answer(z,w)for z in items[k::3])for k in range(3))
            row=dict(seed=i,gate=a,panel=p,reps=n,delay=d,rule=w,n=len(group),all9=sum(hit),
                  edit=change,imagined=imagined,aside=aside,
                  stale=sum(tri(z,w)==tri(z,"other")for z in items[::3]),
                  imaginary_taken=sum(tri(z,w)==tri(z,"other")for z in items[1::3]),
                  unrelated_taken=sum(tri(z,w)==tri(z,"other")for z in items[2::3]),
                  **{k:sum(z[w+k]==z["want"+k]for z in items)for k in ROLES},
                  repairs=sum(x and not y for x,y in zip(hit,norm)),
                  spoils=sum(y and not x for x,y in zip(hit,norm)),
                  delta=sum(hit)-sum(norm),raw_delta=sum(hit)-sum(base),
                  changed=sum(tri(z,w)!=tri(z,"normal")for z in items),
                  vs_clear=sum(tri(z,w)!=tri(z,"clear")for z in items))
            assert row["repairs"]-row["spoils"]==row["delta"]
            assert row["all9"]<=min(change,imagined,aside)
            t["summary"].append(row)
            summary[key+(w,)]=row
    for i,g in sorted({k[:2]for k in by}):
        keys=[k for k in by if k[:2]==(i,g)]
        assert len(keys)==16
        for w in WAYS:
            plus=lambda k,r:summary[k+(w,)][r]-summary[k+("normal",)][r]
            worst=min(plus(k,r)for k in keys for r in ("edit","imagined","aside"))
            stale=max(plus(k,"stale")for k in keys)
            q=dict(seed=i,gate=g,rule=w)
            for p in PLANS:
                k=(i,g,p,3,16)
                q[p]=plus(k,"all9")
                q[p+"_leak"]=summary[k+(w,)]["all9"]-summary[k+("leak",)]["all9"]
            gain=min(q[p+x]for p in PLANS for x in ("","_leak"))
            q.update(worst=worst,stale=stale,changed=sum(summary[k+(w,)]["changed"]for k in keys),
                     vs_clear=sum(summary[k+(w,)]["vs_clear"]for k in keys),
                     screen=int(gain>=4 and worst>=-2 and stale<=2))
            t["decision"].append(q)


def check():
    assert not sys.flags.optimize
    read=lambda name:list(table("tidalpost",name))
    runs=read("runs")
    if not runs:
        assert not any(read(s)for s in ("batches","decision","summary","items"))
        print("TIDALPOST pending")
        return
    seeds={z["seed"]for z in runs}
    assert seeds<={1,2,3}and len(runs)==len(seeds)
    for z in runs:
        assert z["controls"]==2304 and z["threads"]==1 and z["exam"]!=z["replay"]
        assert z["gate_gru"]==3 and (z["fast"],z["scaled"],z["slow"])==(17292,17293,69172)
        for q in ("exam","replay","original","entry","deck","proof","files"):
            assert re.fullmatch("[a-f0-9]{64}",z[q])
    by={}
    for r in read("batches"):
        k=tuple(r[s]for s in ("seed","gate","panel","reps","delay","first"))
        i,a,p,n,d,j=k
        assert i in seeds and a in KINDS and p in PLANS and n in (1,3)
        assert d in (0,8,16,32)and j in range(0,288,24)
        assert 0<=float(r["gap"])<.00002 and k not in by
        for q in ("source","stamp","state","words"):
            assert re.fullmatch("[a-f0-9]{64}",r[q])
        by[k]=r
    assert len(by)==len(seeds)*2*2*2*4*12
    past={(z["seed"],z["arm"],z["context"],z["j"]%288):z for z in table("inrush","items")
          if z["part"]=="edit"and z["context"]in ("no_gap","long_gap")}
    t=defaultdict(list)
    t["items"]=read("items")
    assert len(t["items"])==len(by)*24
    truth={}
    for z in t["items"]:
        i,a,p,n,d,j=(z[k]for k in ("seed","gate","panel","reps","delay","j"))
        receipt=by[i,a,p,n,d,j-j%24]
        assert z["receipt"]==receipt["stamp"][:24]
        assert z["role"]==j%3 and 0<=z["edit_million"]<=1000000
        for w in WAYS:assert 0<=z[w+"mass"]<=1000010
        assert z["basemass"]==z["normalmass"]
        for r in ROLES:
            desc=z["want"+r],z["other"+r]
            assert min(desc)>=0 and max(desc)<131 and truth.setdefault((j,r),desc)==desc
            assert all(-2<=z[w+r]<131 for w in WAYS)
            if p=="both"and n==1 and d in (0,8):
                ref=past[i,a,"long_gap"if d else"no_gap",j]
                assert all(z[w+r]==ref[w+r]for w in ("base","normal","want","other"))
    tally(t)
    assert t["summary"]==read("summary") and t["decision"]==read("decision")
    print("TIDALPOST",len(runs),len(t["items"]),[z for z in t["decision"]if z["rule"]=="chain"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
