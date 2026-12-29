"""Public CROSSCHECK tables. Reconstruct every request and check the actual previous choices."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from crosscheck_cases import branches,deck,pin,proof,WORD

RAW=("models","history","items")
NAMES=("ordinary","silent","near","far")
UNIT=10**9


def score(q):
    p=[q[k]for k in NAMES]
    assert min(p)>=0 and max(p)<=UNIT and abs(sum(p)-UNIT)<1000
    a,b=q["order"],q["second"]
    assert a!=b and a in range(4) and b in range(4)
    assert p[a]>=p[b] and p[b]>=max(v for k,v in enumerate(p)if k!=a)
    assert q["read"]==6 and 0<=q["depth"]<=6
    return sum(p[2:])


def pair(items):
    assert set(items)=={0,1}
    return items[0],items[1]


def rate(i,panel,family,noun,form,stop,pairs):
    effect=back=0
    for a,b in pairs:
        effect+=a["order"]>=2 and b["order"]<2
        back+=a["order"]<2 and b["order"]>=2
    fields={}
    for k,prefix in enumerate(("old_","alt_")):
        part=[p[k]for p in pairs]
        for step,name in enumerate(NAMES):
            fields[prefix+name]=sum(q["order"]==step for q in part)
        fields[prefix+"mass"]=round(sum(score(q)for q in part)/len(part))
        fields[prefix+"verb"]=sum(q["cue"]==q["verb"]for q in part)
        fields[prefix+"other"]=sum(q["order"]>=2 and q["second"]>=2 for q in part)
    return dict(seed=i,panel=panel,family=family,noun=noun,form=form,stop=stop,n=len(pairs),
                removed=effect,introduced=back,net=effect-back,**fields)


def decision(t):
    assert len(t)==4 and {(v["noun"],v["form"])for v in t}=={(0,0),(0,1),(1,0),(1,1)}
    assert all(v["n"]==24 and v["stop"]==0 for v in t)
    return int(sum(v["removed"]for v in t)>=72 and sum(v["introduced"]for v in t)<=4
               and all(v["net"]>0 for v in t))


def summary(models,history,items):
    origin={(r["seed"],r["n"],r["k"]):r for r in rows("lines","intermission") if r["arm"]=="coupled"}
    visits={(r["seed"],r["n"]):r for r in rows("records","intermission") if r["arm"]=="coupled"}
    previous={(r["seed"],r["n"]):r for r in rows("outcomes","intermission") if r["arm"]=="coupled"}
    out={k:[] for k in ("native","purpose","comparison","gates")}
    seeds=[q["seed"]for q in models]
    assert seeds and len(set(seeds))==len(seeds) and set(seeds)<={1,2,3}
    assert set(seeds)=={q["seed"]for q in history}=={q["seed"]for q in items}
    for cfg in models:
        i=cfg["seed"]
        h=[r for r in history if r["seed"]==i]
        tests=[r for r in items if r["seed"]==i]
        assert cfg["history"]==pin(h) and cfg["items"]==pin(tests)
        assert cfg["deck"]==proof(i)and cfg["exam"]==cfg["repeat"]
        assert cfg["charge"]==0 and 0<min(cfg["ms"],cfg["again"])<=max(cfg["ms"],cfg["again"])<3600000
        expected=[(n,k)for n,x in enumerate(deck(i))for k in range(len(x["turns"]))]
        assert [(r["n"],r["k"])for r in h]==expected
        docs=defaultdict(list)
        for r in h:
            n,k=r["n"],r["k"]
            old=origin[i,n,k]
            role,text=deck(i)[n]["turns"][k]
            assert r["role"]==role and r["request"]==pin(text) and visits[i,n]["digest"]==r["prior"]
            for a,b in (("request","request"),("order","selected"),("cue","cue"),("site","site"),
                        ("depth","depth"),("logical","logical"),("read","read"),("bank","memory")):
                assert r[a]==old[b],(n,k,a)
            assert abs(max(r[k]for k in NAMES)-1000*old["confidence"])<=501
            assert len(WORD.findall(text))>max(r["cue"],r["site"])>=0
            score(r)
            tag="all"
            if role=="route":
                tag=("direction" if not old["internal"]else "answer" if old["exact"]else "expression")
            if role=="story":tag="address" if r["order"]>=2 else "else"
            docs[role,tag].append((r,old,previous[i,n]))
        for (role,tag),t in docs.items():
            out["native"].append(dict(seed=i,role=role,group=tag,n=len(t),
                routes=sum(r["order"]>=2 for r,_,_ in t),competing=sum(r["second"]>=2 for r,_,_ in t),
                success=sum(v["narrative"] if role=="story" else a["exact"] if role in ("place","route")
                            else a["quiet"] for _,a,v in t),
                masses=round(sum(score(v)for v,_,_ in t)/len(t))))
        assert [(r["j"],r["k"])for r in tests]==[(j,k)for j in range(24)for k in range(44)]
        bases={};oldgroups=defaultdict(list);pairs=defaultdict(dict);seen={}
        for r in tests:
            j,k=r["j"],r["k"]
            tag,f,n,b,v,s,line,pos=branches(i,j)[k]
            assert (tag,f,n,b,v,s,pin(line),pos)==tuple(r[key]for key in
                ("panel","family","noun","form","alt","stop","request","verb"))
            assert bases.setdefault(j,r["before"])==r["before"]
            assert seen.setdefault((j,pin(line)),r["reading"])==r["reading"]
            if line==deck(i)[4*j]["turns"][1][1]:
                assert r["reading"]==next(u["reading"]for u in h if u["n"]==4*j and u["k"]==1)
            score(r)
            if tag=="prior":oldgroups[f].append(r)
            else:pairs[f,n,b,s,j][v]=r
        assert len(oldgroups)==12 and len(pairs)==16*24
        for f in range(12):
            d=oldgroups[f]
            assert len(d)==24
            out["purpose"].append(dict(seed=i,goal=f,n=len(d),mass=round(sum(map(score,d))/len(d)),
                                   **{name:sum(q["order"]==k for q in d)for k,name in enumerate(NAMES)}))
        for f in range(2):
            for s in range(2):
                sub=[];all_=[]
                for n in range(2):
                    for b in range(2):
                        group=[pair(pairs[f,n,b,s,j])for j in range(24)]
                        sub.append(rate(i,"cell",f,n,b,s,group))
                        all_.extend(group)
                u=rate(i,"total",f,-1,-1,s,all_)
                out["comparison"].extend([*sub,u])
                if not s:
                    out["gates"].append(dict(seed=i,family=f,removed=u["removed"],
                        introduced=u["introduced"],minimum=min(q["net"]for q in sub),
                        influential=decision(sub)))
    return out


def verify():
    tables=summary(**{name:list(rows(name,"crosscheck"))for name in RAW})
    for k,v in tables.items():assert list(rows(k,"crosscheck"))==v,k
    for q in tables["gates"]:print("CROSSCHECK",*q.values())


if __name__=="__main__":verify()
