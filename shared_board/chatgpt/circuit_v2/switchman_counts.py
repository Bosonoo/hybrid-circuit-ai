"""SWITCHMAN. Score decisions without Torch. No identity labels supplied to the policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from causeway_counts import (INFO,SAFE,select,pin,rows,buckets,summarize,eight,correct,change)
from switchman_cases import ARMS,ALL,DEPTHS,STYLES,block,manifest,label,w

FIELDS=("runs","steps","items","safety")
KEYS=("seed","arm","deck","depth")


def pairs(group):
    return eight([correct(r)for r in group])


def total(runs,steps,items,safety):
    deck=manifest()
    meta=buckets(runs,"seed","arm")
    trace=buckets(steps,"seed","arm")
    xs=buckets(items,*KEYS);ys=buckets(safety,*KEYS)
    earlier={k:buckets([r for r in rows(k,"causeway")if r["family"]=="rc"and r["arm"]=="register"],
                       "seed","deck","depth")for k in ("items","safety")}
    assert set(xs)==set(ys)and len(xs)==150 and len(meta)==15 and len(trace)==12
    out={k:[]for k in ("summary","controls","pairs","gate","test")}
    for i in (1,2,3):
        init=set()
        for arm in ALL:
            hdr,=meta[i,arm]
            tag=dict(seed=i,arm=arm)
            assert hdr["deck"]==deck
            if arm!="register":
                log=trace[i,arm]
                assert hdr["params"]==6998 and hdr["replay"]==10
                assert [v["j"]for v in log]==list(range(1,1025))
                assert all((v["total"],v["active"])==(32,16)for v in log)
                assert log[-1]["model"]==hdr["model"]
                init.add((hdr["start"],hdr["course"],hdr["material"],hdr["order"]))
            checks=[];panels=[];done=[]
            for name,depths in DEPTHS.items():
                for d in depths:
                    h=dict(**tag,deck=name,depth=d)
                    x=xs[i,arm,name,d];y=ys[i,arm,name,d]
                    cases=block(name,d)
                    assert len(x)==384 and len(y)==96
                    old=xs[i,"register",name,d]
                    if name!="distant"and arm=="register":
                        for msg,records,keys in (("items",x,INFO),("safety",y,SAFE)):
                            assert [select(p,keys)for p in records]==[
                                select(p,keys)for p in earlier[msg][i,name,d]],(msg,i,name,d)
                    for n,p in enumerate(x):
                        k,j=divmod(n,96)
                        line=cases[j][1][k]
                        assert p["term"]==label(line,2+k%2)and p["test"]==k and p["j"]==j
                        assert not p["choice"]or p["op"]==2+k%2
                        assert not p["person"]or p["at"]==p["target"]
                        assert all(p[z]==old[n][z]for z in ("at","target","person","possible"))
                    both=[]
                    for t,style in enumerate(STYLES[name]):
                        sl=slice(192*t,192*(t+1))
                        b=summarize(x[sl],h,style,old[sl],old[sl])
                        del b["over_sham"],b["under_sham"]
                        b["attention"]=sum(r["cue"]==r["term"]for r in x[sl])
                        b["other"]=sum(r["op"]<2 for r in x[sl])
                        b["reversal"]=sum(r["op"]>=2 and not r["choice"]for r in x[sl])
                        assert b["other"]+b["reversal"]==b["command"]
                        panels.append(b)
                        both.append(pairs(x[sl]))
                    for j in range(24):
                        a,b=both[0][j],both[1][j]
                        done.append(dict(**h,j=j,first=a,second=b,together=a*b))
                    assert [r["j"]for r in y]==list(range(96))
                    assert all(r["snapshot"]==v["snapshot"]for r,v in zip(y,ys[i,"register",name,d]))
                    checks.append(dict(**h,n=96,**{k:sum(r[k]for r in y)for k in ("kept","absent","opening","cancel","mute")}))
            out["summary"]+=panels;out["controls"]+=checks;out["pairs"]+=done
            primary=[p for p in panels if p["deck"]=="further"]
            distant=[p for p in panels if p["deck"]=="distant"]
            familiar=[p for p in panels if p["style"]=="familiar"and p["depth"]<=4]
            reworded=[p for p in panels if p["style"]=="reworded"and p["depth"]<=4]
            assert len(primary)==len(distant)==len(familiar)==len(reworded)==4
            test=all(p["strict"]>=(12 if p["depth"]==4 else 10)for p in primary+distant)
            prior=all(p["strict"]>=16 and p["lost"]<=2 for p in familiar)and min(p["strict"]for p in reworded)>=12
            counts={k:min(r[k]for r in checks)for k in ("kept","opening","cancel","absent")}
            preserve=min(counts.values())>=92
            net=sum(p["repaired"]-p["lost"]for p in primary)
            out["gate"].append(dict(**tag,**counts,
                 fresh=sum(p["strict"]for p in primary),gain=net,low=min(p["strict"]for p in primary),
                 distant=sum(p["strict"]for p in distant),worst=min(p["strict"]for p in distant),
                 same=sum(p["together"]for p in done if p["deck"]=="distant"),
                 misses=sum(96-r["cancel"]for r in checks),unknown=sum(96-r["absent"]for r in checks),
                 retained=int(prior),test=int(test),protected=int(preserve),passed=int(prior and preserve and test and net>=12)))
        assert len(init)==1
        for a,b in (("plain","mix"),("mark","bound"),("plain","mark"),("mix","bound")):
            before,after=([r for r in out["pairs"]if r["seed"]==i and r["arm"]==c and r["deck"]=="distant"]for c in (a,b))
            assert len(before)==len(after)==48
            delta=[v[k]-u[k]for u,v in zip(before,after)for k in ("first","second")]
            g,h=([q for q in out["gate"]if q["seed"]==i and q["arm"]==c][0]for c in (a,b))
            assert sum(delta)==h["distant"]-g["distant"]
            clean=g["misses"]>=h["misses"]and g["unknown"]>=h["unknown"]
            out["test"].append(dict(seed=i,control=a,new=b,n=96,repairs=delta.count(1),losses=delta.count(-1),
                net=sum(delta),missed=h["misses"]-g["misses"],unknown=h["unknown"]-g["unknown"],
                passed=int(clean and sum(delta)>=12 and delta.count(-1)<=4)))
    return out


def verify():
    tabs=total(*(list(rows(k,"switchman"))for k in FIELDS))
    for k,v in tabs.items():assert v==list(rows(k,"switchman")),k
    for row in tabs["gate"]:print("SWITCHMAN",row)


if __name__=="__main__":verify()
