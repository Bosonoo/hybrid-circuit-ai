"""VIADUCT. Anonymous answers from raw hit masks and blind stopping positions."""
from pathlib import Path
import sys,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaduct_cases as c
from loom_counts import rows,buckets
PIN="55df799d8d32dd08f3a08fe3759558aea4bd60a14a4e953153d0f68bbf49e718"
FIELDS=("seed","depth","style","deposit","header")


def measures(q):
    out=dict(zero=0,early=0,late=0,calls=0,solo=0,all_links=0,hits=0,blind=0,one=0,two=0,six=0,oracle=0,
             right_depth=0,no_path=0,ordinary=0,alias=0,reachable_fail=0)
    flags=[]
    for r in q:
        d=r["depth"]
        assert all(0<=r[z]<=2*d for z in ("first","other"))
        assert r["synthetic"]==int(r["j"]>=24)and r["cut"]==r["j"]%d
        out["solo"]+=r["first"]+r["other"]
        whole=(r["first"]+r["other"]==4*d)
        out["all_links"]+=whole
        stops=[r["stop"+str(k)]for k in range(4)]
        bits=[r["hits"+str(k)]for k in range(4)]
        assert all(0<=s<=6 for s in stops)and all(0<=s<64 for s in bits)
        out["early"]+=sum(s<d for s in stops)
        out["late"]+=sum(s>d for s in stops)
        out["zero"]+=stops.count(0)
        out["right_depth"]+=stops.count(d)
        out["calls"]+=sum(min(z+1,6)for z in stops)
        hits=[int(z>0 and bool(b&(1<<(z-1))))for z,b in zip(stops,bits)]
        good=all(hits)
        flags.append(int(good))
        out["hits"]+=sum(hits)
        out["blind"]+=good
        out["alias"if r["synthetic"]else "ordinary"]+=good
        for j,t in ((1,"one"),(2,"two"),(6,"six"),(d,"oracle")):
            out[t]+=all(b&(1<<(j-1))for b in bits)
        out["no_path"]+=not whole and not good
        out["reachable_fail"]+=whole and not good
    assert out["no_path"]+out["reachable_fail"]+out["blind"]==len(q)
    return out,flags


def count(items,runs):
    assert PIN==c.digest()
    data=buckets(items,*FIELDS)
    tag=buckets(runs,*FIELDS)
    assert set(tag)==set(data)==set(itertools.product((1,2,3),c.DEPTHS,c.STYLES,c.PULSES,c.KINDS))
    tables=[]
    outcomes=[]
    for key,(p,)in tag.items():
        i,d,v,m,k=key
        g=data[key]
        assert p["course"]==PIN and c.pin(g)==p["items"]and [r["j"]for r in g]==list(range(c.N))
        # Ideal deposits have no trained parameters. The learned spellings do
        # not enter the fixed signed addressing and code book.
        assert p["activation"]==tag[i,d,v,m,"normal"][0]["activation"]
        if v=="ideal":assert p["proof"]==tag[1,d,v,m,k][0]["proof"]
        ref=data[i,d,v,"one","normal"]
        report,b=measures(g)
        before,a=measures(ref)
        plus=sum(x>y for x,y in zip(b,a))
        minus=sum(x<y for x,y in zip(b,a))
        tables.append(dict(zip(FIELDS,key),**report,repaired=plus,spoiled=minus,net=plus-minus,
                           more=report["blind"]-report["two"]))
    groups=buckets(tables,"seed","style","deposit","header")
    for (i,v,m,k),block in groups.items():
        array={p["depth"]:p for p in block}
        strong=all(array[d]["blind"]>=36 for d in (1,2,3,4))and all(array[d]["more"]>=12 for d in (3,4))
        follow=array[4]["net"]>=12 and max(array[d]["spoiled"]for d in (1,2))<=2
        outcomes.append(dict(seed=i,style=v,deposit=m,header=k,available=int(v!="ideal"),
                    strong=int(strong),follow=int(follow)))
    decisions=[]
    for (m,k),v in buckets(outcomes,"deposit","header").items():
        meaningful=[u for u in v if u["available"]]
        assert len(meaningful)==6
        decisions.append(dict(deposit=m,header=k,passed=int(all(u["strong"]for u in meaningful)),
                          **{s:int(all(x["follow"]for x in meaningful if x["style"]==s))for s in c.STYLES[:2]}))
    return dict(summary=tables,conditions=outcomes,decisions=decisions)


def verify():
    out=count(list(rows("items","viaduct")),list(rows("runs","viaduct")))
    for k,v in out.items():assert v==list(rows(k,"viaduct"))
    print("VIADUCT",out["decisions"])
    return out


if __name__=="__main__":verify()
