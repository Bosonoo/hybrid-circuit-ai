"""INTERMISSION secondary readout. Locate the first divergent piece without an oracle action.

Preview checks the existing forward records without writing anything. Report requires
both directions and the released per-turn signatures. This diagnostic leaves the
registered outcomes unchanged.
"""
from collections import Counter
from pathlib import Path
import argparse, json, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from intermission_cases import deck, pin, audit, ARMS, MIXED, FRESH, SWAPPED, optical
from loom_counts import rows
from report import output

ORDERS = MIXED + SWAPPED
PANELS = {"seen":tuple(optical()), "fresh":FRESH, "switched":SWAPPED, "all":ORDERS}
GROUPS = ("ordinary","end","first","middle","last")
END = 3


def source(j):
    assert 0 <= j < 17
    return GROUPS[j if j < 2 else 2+(j-2)//5]


def classify(target, signals, ids, raw, routes, base):
    """A largest branch is not necessarily causal. Several contribute to the vocabulary."""
    assert len(signals)==15 and len(ids)==len(raw)==len(routes)==len(base) and ids
    assert all(0<=j<17 for j in routes)
    assert END not in ids[:-1]
    default=dict(first_error=-1,wrong_raw=-1,branch=-1,selected_matches=-1,
                 value_at_error=-1,values_exact=-1,lexical_end=-1,
                 base_same=-1,raw_stop=-1,required_stop=-1)
    if target is None:
        return default
    assert 2<=len(target)<=6 and target[-1]==END and END not in target[:-1]
    # The route return has only five lexical sites, even when the examiner
    # can measure a sixth internal position. Report availability separately.
    width=len(target)
    avail=signals[5:5+min(width,5)]
    ok=int(avail==target[:5])
    default.update(values_exact=ok,lexical_end=int(width<=5 and avail[-1]==END))
    assert len(ids)>=width or ids[-1]==END
    mismatch=next((k for k,t in enumerate(target) if k>=len(ids) or ids[k]!=t),None)
    raw_k=next((k for k,t in enumerate(target) if k>=len(raw) or raw[k]!=t),None)
    if raw_k is not None:
        default.update(wrong_raw=raw_k)
    if mismatch is None:
        assert ids==target
        return default
    k=mismatch
    assert k<len(ids)
    branch=routes[k]
    contact=signals[branch-2] if branch>=2 else -1
    default.update(first_error=k,branch=branch,
                   selected_matches=int(contact==raw[k]) if branch>=2 and contact>=0 else -1,
                   value_at_error=int(target[k]==avail[k]) if k<len(avail) else -1,
                   base_same=int(base[k]==raw[k]),raw_stop=int(raw[k]==END),
                   required_stop=int(target[k]==END))
    return default


def load(p):
    assert p.resolve()==p
    return json.loads(p.read_bytes())


def collect(h,i,arms,final):
    d=h/"v2intermission29"/str(i)
    cfg=load(d/"ready.json")["cfg"]
    assert cfg["seed"]==i and cfg["deck"]==audit(i)
    items=[]
    for arm in arms:
        for n in ORDERS:
            x=deck(i)[n]
            def fetch(phase):
                z=load(d/f"{arm}_{n}_{phase}.json")
                pr=z["proof"]
                assert pin(pr)==z["digest"] and (pr["arm"],pr["n"])==(arm,n)
                assert pr["config"]==pin(cfg) and pr["data"]["task"]==pin(x)
                return pr
            pr=fetch("exam")
            if final: assert pr==fetch("repeat")
            v=pr["data"]
            k,=[j for j,(r,_)in enumerate(x["turns"])if r=="route"]
            r=v["history"][k]
            assert r["query"]==pin(x["turns"][k][1])
            c,=v["checks"]
            ok=min(c["gap"])>1.e-6
            target=r["internal"][:c["size"]] if ok else None
            if ok: assert pin(target)==c["code"]
            resp=r["reply"]
            assert resp["attempts"]==sum(a!=b for a,b in zip(r["raw"],r["ids"],strict=True))
            exact=bool(resp["ended"] and not resp["attempts"] and resp["text"].strip().lower()==x["endpoint"].lower())
            parts=classify(target,r["signals"],r["ids"],r["raw"],r["routes"],r["base"])
            items.append(dict(seed=i,arm=arm,n=n,j=x["j"],before_story=x["first"],
                    order=r["order"],correct_order=int(r["order"]==2+int(x["scene"]=="far")),
                    internal=int(ok),width=c["size"],answer=int(exact),start=int(r["raw"][0]!=END),
                    invalid=resp["attempts"],drive=round(r["route"]*1.e6),
                    signature=pin(r),proof=pin(pr),response=pin(resp["text"]),desired=c["code"],**parts))
    return items


def count(items,panel):
    hits=[r for r in items if r["answer"]]
    right=[r for r in items if r["internal"]]
    lost=[r for r in right if not r["answer"]]
    diff=[r for r in lost if r["first_error"]>=0]
    branches=Counter(source(r["branch"])for r in diff)
    def num(f):return sum(f(r)for r in diff)
    return dict(seed=items[0]["seed"],arm=items[0]["arm"],panel=panel,
        tested=len(items),unique_targets=len({r["desired"]for r in items}),
        chosen=sum(r["correct_order"]for r in items),internal=len(right),
        delivered=len(hits),rescued=sum(1-r["internal"]for r in hits),
        retained=sum(r["values_exact"]for r in right),lost=len(lost),different=len(diff),
        silent=num(lambda r:not r["start"]),wrong_first=num(lambda r:r["first_error"]==0),
        suffix=num(lambda r:r["required_stop"]==1 and r["raw_stop"]==0),
        lost_value=num(lambda r:r["value_at_error"]==0),
        available=num(lambda r:r["value_at_error"]==1),
        unavailable=num(lambda r:r["value_at_error"]<0),
        original_agrees=num(lambda r:r["base_same"]==1),
        contact_agrees=num(lambda r:r["selected_matches"]==1),
        **{k:branches[k]for k in GROUPS})


def totals(data,arms,linked):
    out=[]
    receipts={}
    if linked:
        receipts={(r["seed"],r["arm"],r["n"]):r for r in rows("lines","intermission") if r["role"]=="route"}
        visits={(r["seed"],r["arm"],r["n"]):r["digest"] for r in rows("records","intermission")}
    assert data
    assert len(data)==len(set(r["seed"]for r in data))*len(arms)*96
    for i in sorted(set(r["seed"]for r in data)):
        for a in arms:
            cell=[r for r in data if r["seed"]==i and r["arm"]==a]
            assert tuple(r["n"]for r in cell)==ORDERS
            for r in cell:
                x=deck(i)[r["n"]]
                assert (r["j"],r["before_story"])==(x["j"],x["first"])
                if linked:
                    key=i,a,r["n"]
                    y=receipts[key]
                    assert visits[key]==r["proof"]
                    assert all(r[k]==y[k]for k in ("signature","internal","before_story","width","response","invalid"))
                    assert r["answer"]==int(y["exact"] and y["stop"] and y["spoken"] and not y["invalid"])
                    assert (r["order"],r["drive"],r["start"])==(y["selected"],y["route_drive"],y["raw"])
                assert r["internal"]==int(r["values_exact"]>=0)
                assert (r["first_error"]>=0)==(r["branch"]>=0)
                if r["first_error"]>=0:assert r["first_error"]<r["width"]
            for panel,ns in PANELS.items():
                unit=count([r for r in cell if r["n"]in ns],panel)
                assert unit["tested"]==len(ns)
                assert unit["lost"]+unit["delivered"]==unit["internal"]+unit["rescued"]
                assert unit["lost_value"]+unit["available"]+unit["unavailable"]==unit["different"]
                out.append(unit)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("preview","report","verify"))
    p.add_argument("home",type=Path,nargs="?")
    p.add_argument("seeds",type=int,nargs="*")
    a=p.parse_args()
    if a.mode=="preview":
        result=totals(collect(a.home,a.seeds[0],ARMS[:3],False),ARMS[:3],False)
    else:
        if a.mode=="report":
            seeds=sorted({r["seed"]for r in rows("models","intermission")})
            assert not a.seeds or a.seeds==seeds
            data=[r for i in seeds for r in collect(a.home,i,ARMS,True)]
            report=totals(data,ARMS,True)
            for j in range(0,len(data),384):
                output(f"intermission_errors_{1+j//384:03d}.csv",data[j:j+384])
            output("intermission_breakdown_001.csv",report)
        result=totals(list(rows("errors","intermission")),ARMS,True)
        assert result==list(rows("breakdown","intermission"))
    print(" ".join(result[0]))
    for r in result:
        if r["panel"]=="all" or r["arm"]=="coupled":
            print(*r.values())


if __name__=="__main__":
    main()
