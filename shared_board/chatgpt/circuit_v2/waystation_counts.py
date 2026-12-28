"""WAYSTATION. Recount from anonymous masks, with active errors kept distinct from refusals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waystation_cases as c
from roundabout_counts import pack,unpack,rows,buckets
from switchplate_counts import changed
from waystation_cases import pin,ARMS,TESTS,PAIRS

FIELDS=("runs","items","steps","timings")


def grade(s,d,k,j):
    return [c.oracle(f,m[::-1]if r else m,g)[0]for f,m,goals in c.block(s,d,k)[j*2:j*2+2]
            for r in (0,1)for g in goals]


def numbers(row):
    v=unpack(row["pick"])
    old=unpack(row["four"])
    times=unpack(row["when"],7)
    target=grade(row["style"],row["depth"],row["load"],row["j"])
    assert pack(target)==row["gold"]
    def acc(x):return [q==t for q,t in zip(x,target,strict=True)]
    a,b=acc(v),acc(old)
    for p in (0,6):
        for n in range(p,p+3):
            assert v[n+3]==(3-v[n]if v[n]else 0)and times[n+3]==times[n]
    assert all((t==0)==(m==0)for t,m in zip(times,v,strict=True))
    return dict(cases=1,whole=int(all(a)),right=sum(q for q,y in zip(a,target,strict=True)if y),
         quiet=sum(q for q,y in zip(a,target,strict=True)if not y),
         missed=sum(int(not q)for q,y in zip(v,target,strict=True)if y),
         wrong=sum(int(q!=y and q>0)for q,y in zip(v,target,strict=True)if y),
         four=int(all(b)),extra=sum(int(u and not w)for u,w in zip(a,b,strict=True)),
         spoiled=sum(int(w and not u)for u,w in zip(a,b,strict=True)),
         exact=sum(int(e and y>0 and t==row["depth"])for e,y,t in zip(a,target,times,strict=True)))


def total(runs,items,steps,timings):
    bank=buckets(items,"seed")
    trace=buckets(steps,"seed")
    cost=buckets(timings,"seed")
    old={v["seed"]:v for v in rows("runs","roundabout")if v["layer"]=="keep"}
    totals=[];gates=[];differences=[];lengths=[];cross=[]
    assert 0<len(runs)==len(trace)==len(bank)==len(cost)
    schedule=c.seal()
    for run in runs:
        i=run["seed"]
        assert run["deck"]==schedule and all(run[k]==old[i][k]for k in ("writer","parent","previous","old","model"))
        assert run["items"]==pin(bank[i,])and run["steps"]==pin(trace[i,])and run["timings"]==pin(cost[i,])
        x=buckets(bank[i,],"style","depth","load","arm")
        t=buckets(trace[i,],"style","depth","load","arm")
        assert len(x)==len(t)==len(TESTS)*len(ARMS)and len(cost[i,])==len(ARMS)
        assert len(bank[i,])==PAIRS*len(TESTS)*len(ARMS)
        data={}
        for s,d,k in TESTS:
            for a in ARMS:
                hdr=dict(seed=i,style=s,depth=d,load=k,arm=a)
                g=x[s,d,k,a]
                assert [v["j"]for v in g]==list(range(PAIRS))
                assert all(n["bank"]==m["bank"]for n,m in zip(g,x[s,d,k,"advance"],strict=True))
                hist=t[s,d,k,a]
                assert [v["step"]for v in hist]==list(range(1,d+1))
                for v in hist:
                    assert v["n"]==4*PAIRS and all(0<=v[q]<=v["n"]for q in ("direct","aligned","reached","alive","lost"))
                    assert v["alive"]>=v["reached"]and v["aligned"]>=v["reached"]
                seen=[numbers(v)for v in g]
                data[s,d,k,a]=seen
                acc={q:sum(v[q]for v in seen)for q in seen[0]}
                assert acc["right"]+acc["missed"]+acc["wrong"]==PAIRS*8
                totals.append(dict(**hdr,**acc))
        def panel(d,k,a):return data["plain",d,k,a]+data["shift",d,k,a]
        def add(g,key):return sum(u[key]for u in g)
        for a in ARMS:
            for d in c.LENGTH:
                for k in c.WIDTH:
                    tag=dict(seed=i,arm=a,depth=d,load=k)
                    g=panel(d,k,a)
                    lengths.append(dict(**tag,**{q:add(g,q)for q in g[0]}))
                    for b in ("advance","shuffled"):
                        differences.append(dict(**tag,control=b,**changed(panel(d,k,b),g,"whole")))
                cross.append(dict(seed=i,arm=a,depth=d,**changed(panel(d,16,a),panel(d,24,a),"whole")))
        for a in ("blend","sharper","letter"):
            g=panel(6,24,a)
            before=panel(6,24,"advance")
            w=changed(before,g,"whole")
            shift=changed(panel(6,24,"shuffled"),g,"whole")
            drops=max(changed(panel(4,k,"advance"),panel(4,k,a),"whole")["spoils"]for k in c.WIDTH)
            false=sum(256-add(panel(d,k,a),"quiet")for d in c.LENGTH for k in c.WIDTH)
            change=max(add(panel(d,k,"advance"),"quiet")-add(panel(d,k,a),"quiet")for d in c.LENGTH for k in c.WIDTH)
            passed=int(w["after"]>=48 and w["after"]-w["before"]>=12 and
                       shift["after"]-shift["before"]>=12 and drops<=2 and change<=0 and run["previous"]==96)
            gates.append(dict(seed=i,arm=a,**w,over_shuffled=shift["after"]-shift["before"],drops=drops,
                         false=false,risk=change,prior=run["previous"],passed=passed))
    return dict(summary=totals,depth=lengths,changes=differences,loads=cross,gate=gates)


def verify():
    z=total(*(list(rows(k,"waystation"))for k in FIELDS))
    for k,v in z.items():assert list(rows(k,"waystation"))==v,k
    for r in z["gate"]:print("WAYSTATION",r)


if __name__=="__main__":verify()
