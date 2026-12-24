"""Compare the same perfect contacts with and without cold-start silence."""
from collections import defaultdict
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flytale_public import universe,table

SETS=dict(contrast="briefregular",far="farregular")
TIMES=(0,1,7,100)


def grade(t):
    gold=universe()
    vault={(v["seed"],v["arm"],v["panel"],v["j"]):v["answers"]
           for v in table("flyvault","groups")if v["route"]=="store_pair"and v["panel"] in SETS.values()}
    tale={(v["seed"],v["arm"],v["panel"],v["j"]):v for v in table("flytale","groups")
          if v["mode"]=="ideal"and v["panel"]in SETS}
    proof={(v["seed"],v["arm"]):v for v in table("flytale","runs")}
    def key(v):return v["seed"],v["arm"],v["panel"],v["wait"]
    rec={}
    for v in t["runs"]:
        k=v["seed"],v["arm"]
        parent=proof[k]
        assert k not in rec and parent["ref"]==v["vault"]
        assert parent["relay"]==v["model"]and parent["replay"]==v["reader"]
        rec[k]=v
    rows=defaultdict(list)
    blocks=defaultdict(list)
    time=defaultdict(list)
    for k,z in (("groups",rows),("blocks",blocks),("events",time)):
        for v in t[k]:z[key(v)].append(v)
    seen={}
    def norm(v):
        return {k:z for k,z in v.items() if k!="wait"}
    for i,a in sorted(rec):
        for p,w in SETS.items():
            length=96 if p=="far"else 12
            choices={}
            allscores={}
            for b in TIMES:
                k=i,a,p,b
                line=dict(seed=i,arm=a,panel=p,wait=b)
                rr=rows.pop(k)
                bb=blocks.pop(k)
                tt=time.pop(k)
                assert len(rr)==48 and len(bb)==12 and len(tt)==length+1
                assert [v["j"]for v in tt]==list(range(length+1))
                for v in tt:
                    assert 0<=v["early"]<=576 and 0<=v["late"]<=576 and 0<=v["first"]<=576-v["late"]
                agg=defaultdict(int)
                for j,v in enumerate(bb):
                    assert v["j"]==j
                    assert 0<=v["effective"]<=min(v["changed"],v["flips"])<=length*48
                    assert seen.setdefault((p,j),v["input"])==v["input"]
                    for f in ("changed","flips","effective","all"):agg[f]+=v[f]
                assert agg["all"]==576-sum(v["first"]for v in tt)
                assert tt[0]["first"]==576-tt[0]["late"]
                for j,v in enumerate(rr):
                    assert v["j"]==j and v["target"]==gold[p][j]
                    assert all(re.fullmatch("[abcdefx]{12}",v[f]) for f in ("after","before"))
                    if b:
                        old=tale[i,a,p,j]
                        assert (old["answer"],old["before"])==(v["after"],v["before"])
                    agg["reference_diff"]+=sum(x!=y for x,y in zip(v["after"],vault[i,a,w,j]))
                    agg["whole"]+=int(v["after"]==v["target"])
                    for x,y,z in zip(v["target"],v["before"],v["after"]):
                        agg["before"]+=x==y
                        agg["after"]+=x==z
                        agg["repairs"]+=int(x!=y and x==z)
                        agg["spoils"]+=int(x==y and x!=z)
                if b:
                    for name,v in (("rows",rr),("blocks",bb),("events",tt)):
                        x=[norm(q)for q in v]
                        assert seen.setdefault((i,a,p,name),x)==x
                assert agg["before"]==tt[-1]["early"]and agg["after"]==tt[-1]["late"]
                assert agg["after"]==agg["before"]+agg["repairs"]-agg["spoils"]
                choices[b]="".join(r["after"]for r in rr)
                allscores[b]=agg
                t["panels"].append(dict(**line,open_early=tt[0]["early"],open_late=tt[0]["late"],
                    first=next((q["j"]for q in tt if q["first"]),-1),**dict(agg)))
            x,y=allscores[0],allscores[7]
            c=list(zip(choices[0],choices[7],"".join(gold[p])))
            fix=sum(m!=z and n==z for m,n,z in c)
            lose=sum(m==z and n!=z for m,n,z in c)
            assert x["after"]+fix-lose==y["after"]
            loss=x["whole"]-y["whole"]
            t["decision"].append(dict(seed=i,arm=a,panel=p,clean=x["after"],wait=y["after"],
                whole=x["whole"],paused=y["whole"],lost=loss,different=sum(m!=n for m,n,z in c),
                repaired=fix,spoiled=lose,original_diff=x["reference_diff"],
                material=int(loss>=4 or lose-fix>=48)))
    assert not rows and not blocks and not time


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","blocks","events","groups"):t[k]=list(table("flyfirst",k))
    grade(t)
    for k in ("panels","decision"):assert t[k]==list(table("flyfirst",k))
    print("FLYFIRST",len(t["runs"]),sum(v["material"]for v in t["decision"]))


if __name__=="__main__":check()
