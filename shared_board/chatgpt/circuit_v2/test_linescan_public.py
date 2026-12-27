"""Check LINESCAN on the complete synthetic table. No weights or framework needed."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as c
from test_propername_public import table

SITES=("first","sixth","incoming","lexical")
POINTS=(0,100,32000)
SPLITS=(("practice",0,300),("monitor",300,415),("reserved",415,529))
TARGETS=("from_stop","service","target")
RIDGE=(.001,.1,1.)
RAW=("attempts","runs","tokens","cells","decode","outputs")
DERIVED=("readable","comparisons")


def pack(v):
    return "x"+bytes(v).hex()


def unpack(q,n,limit=24):
    v=bytes.fromhex(q[1:])
    assert q==pack(v)and len(v)==n and max(v)<=limit
    return v


def check(t):
    def key(v):return v["seed"],v["arm"]
    prior={key(r):r for r in table("tramline","endpoints")}
    original={key(r):r for r in table("tramline","forms")if str(r["form"])=="0"}
    attempts={key(r):r for r in t["attempts"]}
    expected={k for k,r in attempts.items()if r["confirmed"]}
    seen=set()
    allrows=sum((list(group)for group in c.seats()),[])
    assert len(allrows)==529 and len(set(allrows))==529
    stats=defaultdict(list)
    samples={}
    for u in t["runs"]:
        i,a=k=key(u)
        assert k in expected and k not in seen and k in prior and i in (1,2,3)and a in c.ARMS
        seen.add(k)
        assert u["gold"]==c.DECK and u["exam"] and u["replay"] and len(u["sources"])==64
        raw=[z for z in t["tokens"]if key(z)==k]
        assert len(raw)==4 and [z["form"]for z in raw]==list(range(4))
        for z in raw:
            assert z["rows"]==529 and z["shared"]==z["any_stop"]==0
            assert z["single"]==46 and z["width"]==(10,11,13,13)[z["form"]]
        acts=[z for z in t["outputs"]if key(z)==k]
        assert sorted(z["step"]for z in acts)==list(POINTS)
        for z in acts:
            out=unpack(z["output"],529)
            ref=unpack(z["old"],114)
            encoded=c.code("".join(chr(n+97)for n in ref))
            assert encoded==original[k]["unmasked"]
            n=sum(v==r[2]for r,v in zip(allrows[415:],out[415:],strict=True))
            assert n==z["held"]
            assert sum(v!=b for b,v in zip(ref,out[415:],strict=True))<=z["different"]<=114
        changed=next(z["different"]for z in acts if z["step"]==32000)
        cells=[z for z in t["cells"]if key(z)==k]
        assert len(cells)==12 and {(z["site"],z["step"])for z in cells}=={(m,n)for m in SITES for n in POINTS}
        for z in cells:
            if z["site"]!="lexical"or z["step"]==0:
                ck=(i,z["site"])
                assert samples.setdefault(ck,z["signature"])==z["signature"]
            assert abs(sum(z[q]for q in (*TARGETS,"other"))-1000000)<=2
            assert 0<=min(z[q]for q in (*TARGETS,"other","random"))
        results={}
        for z in t["decode"]:
            if key(z)!=k:continue
            name=z["which"]
            step=z["step"]
            assert name in TARGETS and step in POINTS and z["site"]in SITES
            assert z["permuted"]in (0,1)and z["penalty"]in (1,100,1000)
            _,lo,hi=next(p for p in SPLITS if p[0]==z["split"])
            labels=unpack(z["choices"],hi-lo,23)
            j=TARGETS.index(name)
            assert sum(r[j]==v for r,v in zip(allrows[lo:hi],labels,strict=True))==z["hits"]
            u=(step,z["site"],z["permuted"],z["penalty"],name,z["split"])
            assert u not in results
            results[u]=z["hits"]
        assert len(results)==3*4*2*3*3*3
        def score(site,target,stage="reserved",shuffle=0):
            return results[32000,site,shuffle,100,target,stage]
        first,both,weak=[score("incoming",q)for q in TARGETS]
        m,n=[score("incoming",q,shuffle=1)for q in TARGETS[:2]]
        learn=score("lexical","target","practice")
        final=score("lexical","target")
        valid=int(changed<=1)
        row=dict(seed=i,arm=a,origin=first,service=both,dest=weak,
                 false_origin=m,false_service=n,after_fit=learn,after_held=final,
                 different=changed,valid=valid,
                 available=int(min(first,both)>=103 and min(first-m,both-n)>=57 and weak<=22),
                 confined=int(learn>=285 and final<=22))
        t["readable"].append(row)
        stats[a].append(row)
    assert seen==expected
    for a,z in sorted(stats.items()):
        t["comparisons"].append(dict(arm=a,n=len(z),accurate=sum(r["valid"]for r in z),
             ingredients=sum(r["available"]for r in z),limited=sum(r["confined"]for r in z),
             pattern=int(len(z)==3 and all(r["valid"]and r["available"]and r["confined"]for r in z))))


if __name__=="__main__":
    assert not sys.flags.optimize
    rows=defaultdict(list)
    for name in RAW:rows[name]=list(table("linescan",name))
    check(rows)
    assert rows["runs"]
    for name in DERIVED:assert list(table("linescan",name))==rows[name],name
    print("LINESCAN",len(rows["runs"]),rows["comparisons"])
