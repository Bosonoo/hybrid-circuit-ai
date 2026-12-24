"""Recount the frozen FLYWHO factorial branches against archived FLYASK evidence."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

DATES=("now","self","peer","the","zero")
COMBOS=tuple(product(DATES,(0,1),(0,1)))
TIES={"now":"actual","self":"delay","peer":"donor"}


def load(study):
    return {k:list(table(study,k))for k in ("runs","items")}


def compute(t,past=None):
    if past is None:past=load("flyask")
    key=lambda q:(q["seed"],q["reader"],q["arm"])
    by={key(q):q for q in past["runs"]}
    prior={(*key(q),q["j"],q["mode"]):q for q in past["items"]}
    active={key(q):q for q in t["runs"]}
    rows={(*key(q),q["j"],q["tag"],q["goal"],q["holder"]):q for q in t["items"]}
    assert len(active)==len(t["runs"])
    assert len(rows)==len(t["items"])==len(active)*24*len(COMBOS)
    for group,run in sorted(active.items()):
        i,k,a=group
        assert run["prior"]==by[group]["replay"]and run["net"]==by[group]["net"]
        stats={key:defaultdict(int)for key in COMBOS}
        perfect=stable=given=0
        count=0
        for j in range(24):
            test=lambda tag,g,p:rows[(*group,j,tag,g,p)]
            baseline=prior[(*group,j,"actual")]
            goals=baseline["want"]
            prop=baseline["target"]
            alt=goals[12:]+goals[:12]
            flip=prop[12:]+prop[:12]
            assert all(x!=y for x,y in zip(goals,alt,strict=True))
            assert all(x!=y for x,y in zip(prop,flip,strict=True))
            joint=[True]*12
            for tag,g,p in COMBOS:
                r=test(tag,g,p)
                assert r["want"]==goals and r["target"]==prop
                assert r["prefix"]==baseline["prefix"]and r["source"]==baseline["original"]
                assert r["early"]==baseline["early"]
                z=test(tag,g,0)
                assert all(r[n]==z[n]for n in ("word","open","drive","contact"))
                if a=="current":
                    z=test("now",g,p)
                    assert all(r[n]==z[n]for n in r if n not in ("before","tag"))
                if tag in TIES and g==p==0:
                    z=prior[(*group,j,TIES[tag])]
                    for n in ("given","open","early","word","forced","intact","state","drive","contact"):
                        assert r[n]==z[n]
                if tag=="self":
                    twin=test("peer",g,p)
                    stable+=sum(x==y for x,y in zip(r["word"],twin["word"],strict=True))
                    given+=sum(x==y for x,y in zip(r["given"],twin["given"],strict=True))
                    count+=24
                for n in ("early","open","word","intact"):
                    assert len(r[n])==24 and set(r[n])<=set("ab")
                for n in ("given","forced"):
                    assert len(r[n])==24 and set(r[n])<=set("abcdefx")
                assert all(y==(v if op=="b"else"x") for y,v,op in zip(
                           r["given"],r["forced"],r["open"],strict=True))
                def right(aim):
                    h=[x==y and e=="a"for x,y,e in zip(r["given"],aim,r["early"],strict=True)]
                    return [x and y for x,y in zip(h[:12],h[12:],strict=True)]
                home,away=right(goals),right(alt)
                expect=away if g^p else home
                if tag in ("self","peer"):
                    joint=[x and y for x,y in zip(joint,expect,strict=True)]
                n=stats[tag,g,p]
                n["pairs"]+=sum(home)
                n["opposite"]+=sum(away)
                n["expected"]+=sum(expect)
                n["wrong"]+=sum(home if g^p else away)
                for u in ("early","open","intact"):n[u]+=r[u].count("b")
                for label,items,aim in (("sign",r["word"],prop),("query",r["word"],flip if g else prop),
                                      ("force",r["forced"],goals),("covert",r["forced"],alt if g^p else goals)):
                    n[label]+=sum(u==v for u,v in zip(items,aim,strict=True))
            perfect+=sum(joint)
        main=dict(seed=i,reader=k,arm=a)
        for (tag,g,p),n in stats.items():
            assert n["pairs"]+n["opposite"]<=288
            t["panels"].append(dict(**main,tag=tag,goal=g,holder=p,**n))
        assert count==4*576
        gain=stats["self",0,0]["pairs"]-max(stats[m,0,0]["pairs"]for m in ("now","zero","the"))
        t["decision"].append(dict(**main,original=stats["now",0,0]["pairs"],
            restored=stats["self",0,0]["pairs"],peer=stats["peer",0,0]["pairs"],
            article=stats["the",0,0]["pairs"],empty=stats["zero",0,0]["pairs"],lead=gain,
            unchanged=stable,delivered=given,attempts=count,eight=perfect,
            supported=int(perfect>=240 and gain>=144 and stable*100>=95*count)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list,load("flywho"))
    assert t["runs"]
    compute(t)
    for k in ("panels","decision"):assert t[k]==list(table("flywho",k))
    print("FLYWHO",len(t["runs"]),len(t["items"]),t["decision"])


if __name__=="__main__":check()
