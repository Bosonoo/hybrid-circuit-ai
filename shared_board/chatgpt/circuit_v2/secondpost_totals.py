"""SECONDPOST. Exact spelling and false uptake on paired reports."""
from collections import Counter,defaultdict

PANEL=("familiar","editor","facts","both","no_gap","long_gap")
ARMS=("delayed","bag","label","gru","temporary","hold","examiner","erase","exchange")
KINDS=("job","tool","effect")


def passed(panel,base,hold):
    accepted=all(panel["role"+str(k)]>=231 for k in range(3))
    safe=panel["stale"]*20<=panel["revised"]and panel["false"]*20<=panel["imagined"]
    return accepted and safe and panel["whole"]>=48 and panel["right"]-max(base["right"],hold["right"])>=48


def decisions(t,i):
    items={z["j"]:z for z in t["items"]if z["seed"]==i}
    assert sorted(items)==list(range(1728))
    by=defaultdict(dict)
    for z in t["words"]:
        if z["seed"]!=i:continue
        a=z["arm"]
        assert a in ARMS and z["j"]not in by[a]
        assert all(0<=z[k]<=1000000 for k in ("first","second","gap","read"))
        by[a][z["j"]]=z
    lookup={}
    for a,d in by.items():
        assert d.keys()==items.keys()
        for p in PANEL:
            selected=[v for v in items.values()if v["panel"]==p]
            assert len(selected)==288
            grouped=defaultdict(list)
            count=Counter()
            for v in selected:
                obs=d[v["j"]]
                role=v["role"]
                k=str(role)
                count["g"+k]+=obs["second"]
                count["begin"]+=obs["first"]
                count["question"]+=obs["read"]
                count["delay"]+=obs["gap"]
                for name in KINDS:
                    x=obs[name]
                    before=v[name+"_old"]
                    after=v[name+"_new"]
                    ok=int(x==(before if role else after))
                    count[name]+=ok
                    count["role"+k]+=ok
                    count["right"]+=ok
                    grouped[v["group"],v["world"]].append(ok)
                    if before!=after:
                        count[("revised","imagined","other")[role]]+=1
                        count[("stale","false","leak")[role]]+=x==(before if role==0 else after)
            assert len(grouped)==96 and all(len(q)==9 for q in grouped.values())
            whole=sum(all(g)for g in grouped.values())
            assert count["revised"]==count["imagined"]==count["other"]==192
            cols="right job tool effect role0 role1 role2 revised imagined other stale false leak begin g0 g1 g2 delay question"
            row=dict(seed=i,panel=p,arm=a,whole=whole,**{k:count[k]for k in cols.split()})
            row["contrast"]=2*row["g0"]-row["g1"]-row["g2"]
            t["panels"].append(row)
            lookup[a,p]=row
    if "delayed"not in by:return
    for a,d in by.items():
        if a=="delayed":continue
        g=defaultdict(Counter)
        for j,v in items.items():
            x=by["delayed"][j]
            y=d[j]
            for k in KINDS:
                goal=v[k+("_old"if v["role"]else"_new")]
                ok=x[k]==goal
                control=y[k]==goal
                bucket=g[v["panel"]]
                bucket["repair"]+=ok and not control
                bucket["spoil"]+=control and not ok
                bucket["same"]+=x[k]==y[k]
                if a=="exchange":
                    donor=j+(1,-1,0)[v["role"]]
                    assert y[k]==by["delayed"][donor][k]
                    if v["role"]==2:assert y[k]==x[k]
                if a=="erase"and "temporary"in by:assert y[k]==by["temporary"][j][k]
        for p,s in g.items():
            assert s["repair"]-s["spoil"]==lookup["delayed",p]["right"]-lookup[a,p]["right"]
            t["changes"].append(dict(seed=i,panel=p,versus=a,**dict(s)))
    if len(by)!=len(ARMS):return
    for a in ARMS[:4]:
        results=[passed(lookup[a,p],lookup["temporary",p],lookup["hold",p])for p in ("familiar","both")]
        drop=lookup[a,"no_gap"]["right"]-lookup[a,"long_gap"]["right"]
        t["decision"].append(dict(seed=i,arm=a,familiar=int(results[0]),both=int(results[1]),
             drop=drop,passed=int(all(results)and 100*drop<=3*864)))
