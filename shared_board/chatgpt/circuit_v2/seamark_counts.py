"""Recount controlled memory reads with independent code and no private files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seamark_cases import STAGES,SOURCES,SITES,identity,key,N,pin
from loom_counts import rows

RAW=("runs","visits","notes","direct","choices")


def check_chain(z,needed):
    bits=z["chain"]
    n=z["count"]
    assert 1<=needed<=n and 0<=bits<2**n
    assert z["first"]==next((k+1 for k in range(n)if not (bits>>k)&1),0)
    return (bits>>(needed-1))&1


def transition(left,right):
    assert set(left)==set(right)and left
    return dict(repaired=sum(left[k]<right[k]for k in left),
                spoiled=sum(left[k]>right[k]for k in left),
                before=sum(left.values()),after=sum(right.values()))


def book(cards):
    keys={(j,s)for j in range(N)for s in SOURCES}
    assert cards.keys()==keys
    return dict(n=len(keys),success=sum(cards.values()),
        paired=sum(cards[j,s]and cards[j+1,s]for j in range(0,N,2)for s in SOURCES),
        complete=sum(all(cards[j+t,s]for t in (0,1)for s in SOURCES)for j in range(0,N,2)))


def flags(missing,damage,hard,links):
    return dict(interference=int(damage["spoiled"]>=8 and damage["repaired"]<=2),
                sites=int(hard["repaired"]-hard["spoiled"]>=8),
                deposit=int(missing>0 and links*2>=missing))


def unit(i,visits,notes,direct,choices):
    K=key(i)
    assert len(visits)==N and len(notes)==N*2 and len(direct)==N*4 and len(choices)==N*32
    q={(v["j"],v["source"]):v for v in notes}
    d={(v["j"],v["bank"]):v for v in direct}
    w={(v["j"],v["source"],v["bank"],v["arm"]):v for v in choices}
    assert (len(q),len(d),len(w))==(len(notes),len(direct),len(choices))
    for j,item in enumerate(visits):
        z=K[j]
        assert item["j"]==j and item["design"]==pin(z)and item["repeat"]==item["exam"]
        for group,group_rows in (("choices",choices),("direct",direct),("notes",notes)):
            assert item[group]==pin([p for p in group_rows if p["j"]==j])
        for loc in STAGES:
            r=d[j,loc]
            assert r["count"]==len(z["words"])-1
            assert check_chain(r,z["length"])==r["exact"]
            for s in SOURCES:
                a=w[j,s,loc,"live"]
                for name in SITES:
                    b=w[j,s,loc,name]
                    assert b["count"]==r["count"]and b["needed"]==z["length"]
                    assert b["wanted"]==check_chain(b,z["length"])
                    assert b["expected"]==z["location"]and b["goal"]==2+int(z["length"]>1)
                    assert b["correct_type"]==int(b["type"]==b["goal"])
                    assert b["native"]==int(name=="live"and s==loc)
                    assert b["exact"]+b["opposite"]<=1
                    if b["depth"]==z["length"]:assert (b["gap"],b["exact"])==(b["wanted_gap"],b["wanted"])
                    if b["stopped"]==z["length"]:assert b["guided"]==b["wanted"]
                    assert all(b[k]==w[j,s,s,"live"][k]for k in ("type","chosen","sites","maxsite"))
                if s==loc:
                    assert a["exact"]==q[j,s]["internal"]and q[j,s]["state"]==q[j,s]["before"]
                    assert q[j,s]["actual"]+q[j,s]["other"]<=q[j,s]["spoken"]
    tests={}
    current={(j,s):w[j,s,s,"live"]for j,s in q}
    for prop in ("actual","other","spoken","proposed"):
        tests[prop]={k:v[prop]for k,v in q.items()}
    tests["selected"]={k:int(v["chosen"]==v["expected"])for k,v in current.items()}
    for prop in ("correct_type","exact","opposite","wanted","guided"):
        tests[prop]={k:v[prop]for k,v in current.items()}
    tests["other_query"]={(j,s):w[j,SOURCES[int(s=="account")],s,"live"]["exact"]for j,s in q}
    for loc in STAGES:
        tests["bank_"+loc]={(j,s):w[j,s,loc,"live"]["exact"]for j,s in q}
        tests["edge_"+loc]={(j,s):d[j,loc]["exact"]for j,s in q}
        tests["chain_"+loc]={(j,s):int(not w[j,s,loc,"live"]["first"])for j,s in q}
    for arm in SITES[1:]:
        tests[arm]={(j,s):w[j,s,s,arm]["exact"]for j,s in q}
    stats=[dict(seed=i,test=p,**book(t),**transition(tests["exact"],t))for p,t in tests.items()]
    changes=[]
    for left,right in zip(STAGES,STAGES[1:]):
        for variant in ("bank","edge","chain"):
            changes.append(dict(seed=i,stage=right,kind=variant,**transition(tests[variant+"_"+left],tests[variant+"_"+right])))
    missing={k for k,u in tests["exact"].items()if not u}
    biased=sum(not tests["edge_facts"][k]for k in missing)
    damage=transition(tests["bank_facts"],tests["exact"])
    peak=transition(tests["exact"],tests["peak"])
    gate=dict(seed=i,miss=len(missing),wrong_goal=sum(1-tests["correct_type"][k]for k in missing),
            other=sum(tests["opposite"][k]for k in missing),available=sum(tests["wanted"][k]for k in missing),
            recovered=sum(tests["guided"][k]for k in missing),early_edge_bad=biased,
            eroded=damage["spoiled"],regained=damage["repaired"],hard_net=peak["after"]-peak["before"],
            **flags(len(missing),damage,peak,biased))
    return stats,changes,gate


def total(table):
    sets={r["seed"]for r in table["runs"]}
    assert len(table["runs"])==len(sets)>0 and sets<={1,2,3}
    assert all({r["seed"]for r in a}==sets for a in table.values())
    out=dict(summary=[],changes=[],gates=[])
    for run in table["runs"]:
        i=run["seed"]
        parts={k:[r for r in table[k] if r["seed"]==i]for k in RAW[1:]}
        assert run["design"]==identity(i)and run["charge"]==0 and all(run[k]==pin(t)for k,t in parts.items())
        stats,changes,gate=unit(i,**parts)
        out["summary"].extend(stats)
        out["changes"].extend(changes)
        out["gates"].append(gate)
    return out


def verify():
    result=total({k:list(rows(k,"seamark"))for k in RAW})
    for k,v in result.items():assert v==list(rows(k,"seamark")),k
    for row in result["gates"]:print("SEAMARK",row)


if __name__=="__main__":verify()
