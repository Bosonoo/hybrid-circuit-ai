"""ROUNDABOUT. Recompute each score and donor response from compact public choice records."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import roundabout_cases as c
from loom_counts import rows,buckets
from roundabout_cases import N,ARMS,pin,BUDGETS,tests

STEPS=tuple(range(1,7))
LABELS=("before","keep")
FIELDS=("runs","items","timings")


def pack(v,radix=3):
    assert len(v)==12 and all(0<=n<radix for n in v)
    return sum(n*radix**j for j,n in enumerate(v))


def unpack(bits,radix=3):
    assert 0<=bits<radix**12
    return [bits//radix**j%radix for j in range(12)]


def mirror(x):
    return [v for k in (6,0)for v in x[k:k+6]]


def answers(s,d,j):
    g=c.block(s,d)
    rows0=[c.oracle(f,m[::-1]if r else m,target)
           for f,m,goals in g[2*j:2*j+2]for r in (0,1)for target in goals]
    return [x[0]for x in rows0],[x[1]for x in rows0]


def total(runs,items,timings):
    old={(v["seed"],v["arm"]):v for v in rows("runs","viaductr")}
    data=buckets(items,"seed","layer")
    jobs=buckets(timings,"seed","layer")
    assert 0<len(runs)==len(data)==len(jobs)
    series=[];full=[];gates=[]
    deck=c.seal()
    for header in runs:
        i,b=header["seed"],header["layer"]
        z=old[i,b]
        assert z["exam"]==header["parent"]and z["writer"]==header["writer"]and z["model"]==header["model"]
        assert header["deck"]==deck and header["items"]==pin(data[i,b])and header["time"]==pin(jobs[i,b])
        assert len(jobs[i,b])==len(ARMS)and len(data[i,b])==len(tests())*len(ARMS)*N
        panel=buckets(data[i,b],"style","depth","arm")
        for s,d in tests():
            g=panel[s,d,"advance"]
            for a in ARMS:
                records=panel[s,d,a]
                assert [w["j"]for w in records]==list(range(N))
                acc=[]
                for j,x in enumerate(records):
                    assert x["bank"]==g[j]["bank"]and x["menu"]==g[j]["menu"]
                    gold,hops=answers(s,d,j)
                    choices=[unpack(x["pick"+str(n)])for n in STEPS]
                    ally=[unpack(g[j]["pick"+str(n)])for n in STEPS]
                    delay=[unpack(x["at"+str(n)],7)for n in STEPS]
                    assert x["gold"]==pack(gold)and x["need"]==pack(hops,7)
                    for n,(v,mom,reference)in enumerate(zip(choices,delay,ally,strict=True),1):
                        assert all((t==0)==(k==0)and t<=n for t,k in zip(mom,v,strict=True))
                        if a=="borrow":assert v==mirror(reference)
                        for k in (0,6):
                            assert all(v[m+3]==(3-v[m]if v[m]else 0)for m in range(k,k+3))
                        if n not in BUDGETS:continue
                        hit=[int(k==t)for k,t in zip(v,gold,strict=True)]
                        good=sum(y for y,t in zip(hit,gold,strict=True)if t)
                        decline=sum(y for y,t in zip(hit,gold,strict=True)if not t)
                        oldhit=[k==t for k,t in zip(choices[0],gold,strict=True)]
                        donor=mirror(gold)
                        pairs=[k for k,t in enumerate(gold)if t and reference[k]==t]
                        acc.append(dict(budget=n,n=12,right=good,quiet=decline,whole=int(all(hit)),
                           original=sum(oldhit),active=8,miss=sum(int(not k)for k,t in zip(v,gold,strict=True)if t),
                           timing=sum(hit[k]and t==mom[k]for k,t in enumerate(hops)if t),
                           first=sum(int(y and not any(w[k]==gold[k]for w in choices[:n-1]))for k,y in enumerate(hit)if gold[k]),
                           repairs=sum(y and not x for y,x in zip(hit,oldhit,strict=True)),
                           spoils=sum(int(x and not y)for y,x in zip(hit,oldhit,strict=True)),
                           spoil_go=sum(int(oldhit[k]and not hit[k])for k,t in enumerate(gold)if t),
                           follow=sum(v[k]==donor[k]for k in pairs),possible=len(pairs),
                           donor=sum(k==t for k,t in zip(v,donor,strict=True)if t)))
                for n in BUDGETS:
                    chosen=[v for v in acc if v["budget"]==n]
                    assert len(chosen)==N
                    series.append(dict(seed=i,layer=b,style=s,depth=d,arm=a,budget=n,
                                       **{k:sum(v[k]for v in chosen)for k in chosen[0]if k!="budget"}))
        table=[v for v in series if v["seed"]==i and v["layer"]==b]
        for (a,d,n),g in buckets(table,"arm","depth","budget").items():
            full.append(dict(seed=i,layer=b,arm=a,depth=d,budget=n,groups=N*len(g),lowest=min(x["whole"]for x in g),
                     **{k:sum(v[k]for v in g)for k in acc[0]if k!="budget"}))
        best={(v["arm"],v["depth"]):v for v in full if v["seed"]==i and v["layer"]==b and v["budget"]==6}
        core=[best["advance",k]for k in c.DEPTHS]
        worst=min(t["lowest"]for t in core[:3])
        spoils=core[0]["spoil_go"]
        short=core[2]["whole"]
        long=core[3]["whole"]
        against=[short-best[a,4]["whole"]for a in ("hold","mixup")]
        none=sum(t["n"]-t["active"]for t in core)
        false=none-sum(t["quiet"]for t in core)
        right=sum(t["right"]for t in core)
        possible=sum(best["borrow",d]["possible"]for d in c.DEPTHS)
        follows=sum(best["borrow",d]["follow"]for d in c.DEPTHS)
        assert possible==right and none==len(tests())*N*4
        passed=int(worst>=12 and long>=60 and short>=64 and against[0]>=48 and against[1]>=32 and
                   spoils<=2 and 100*false<=2*none and possible>0 and 10*follows>=9*possible)
        gates.append(dict(seed=i,layer=b,minimal=worst,four=short,six=long,over_hold=against[0],over_mix=against[1],
                     spoils=spoils,unavailable=none,false=false,follows=follows,right=right,active=2*none,passed=passed))
    return dict(summary=series,depth=full,gate=gates)


def verify():
    out=total(*(list(rows(k,"roundabout"))for k in FIELDS))
    for k,v in out.items():assert list(rows(k,"roundabout"))==v
    for r in out["gate"]:print("ROUNDABOUT",r)


if __name__=="__main__":verify()
