"""RELAYTRACE. Examine allocation and the fixed-trajectory ceiling.

Public inputs are the numbered RELAYTIME CSVs. No models or source texts.
"""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_relaytime_public import rows,key

PANELS=("common","novel","location","challenge")
KINDS=("job","tool","effect")
SIZES=(288,288,576,96)


def stats(x,read,verified):
    a,i=key(x[0])
    gru=a=="bareequalres"
    def outcome(r,d):return read[r["idx"],d]
    def good(r,d):return outcome(r,d)["ok"]
    def stopped(r):return 1 if gru else r["timed"]
    fixed=1 if gru else 2
    def rule(r):return 1+int(r["kind"]=="job"and not gru)
    allot=[]
    curves=[]
    def panels(p,k):
        labels=PANELS[:2]if p=="joint"else (p,)
        return [r for r in x if r["panel"]in labels and (k=="all"or r["kind"]==k)]
    for p in (*PANELS,"joint"):
        for k in (*KINDS,"all"):
            q=panels(p,k)
            n=len(q)
            expected=576 if p=="joint"else SIZES[PANELS.index(p)]
            assert n==expected//(1 if k=="all"else 3)
            head=dict(actor=a,seed=i,panel=p,kind=k,n=n,verified=verified)
            groups=defaultdict(list)
            groups_by_case=defaultdict(list)
            for r in q:
                groups[r["panel"],r["kind"]].append(r)
                groups_by_case[r["panel"],r["block"]].append(r)
            def complete(choice):
                return sum(all(good(r,choice(r))for r in z) for z in groups_by_case.values())
            shifted=Fraction(0)
            differing=0
            for part in groups.values():
                counts=Counter(map(stopped,part))
                denom=len(part)-1
                # Every possible other stopping time in the same panel and
                # question kind occurs exactly once in a full set of shifts.
                num=sum(sum(c*good(r,d)for d,c in counts.items())-good(r,stopped(r))for r in part)
                shifted+=Fraction(num,denom)
                differing+=len(part)-max(counts.values())
            selected=sum(good(r,stopped(r))for r in q)
            typed=sum(good(r,rule(r))for r in q)
            used=sum(stopped(r)for r in q)
            base=sum(good(r,fixed)for r in q)
            ds=tuple(range(1,2 if gru else 9))
            reachable=sum(any(good(r,d)for d in ds)for r in q)
            assert max(base,typed,selected,shifted)<=reachable<=n
            allot.append(dict(**head,learned=selected,rule=typed,passes=used if not gru else 0,
              rule_passes=sum(rule(r)for r in q)if not gru else 0,within_num=shifted.numerator,
              within_den=shifted.denominator,changes_from_mode=differing,
              rule_changes=sum(stopped(r)!=rule(r)for r in q),
              groups=len(groups_by_case),learned_groups=complete(stopped),rule_groups=complete(rule),
              fixed=base,ever=reachable,missing=n-reachable,
              quarter=int((n-reachable)*4>n-base)))
            for d in ds:
                before=max(1,d-1)
                win=lambda r:good(r,d)
                old=lambda r:good(r,before)
                agree=lambda r:outcome(r,d)["response"]==outcome(r,before)["response"]
                same=int(d>1)
                curves.append(dict(**head,depth=d,correct=sum(map(win,q)),
                     whole=complete(lambda r:d),repaired=sum(win(r)and not old(r)for r in q),
                     spoiled=sum(old(r)and not win(r)for r in q),unchanged=same*sum(map(agree,q)),
                     stuck=same*sum(agree(r)and not win(r)for r in q),
                     confident_wrong=sum(not win(r)and float(outcome(r,d)["peak"])>=.95 for r in q)))
    result={z["panel"]:z for z in allot if z["kind"]=="all"}
    def gain(p,amount=12):
        r=result[p]
        return r["learned"]-amount>=max(r["rule"],Fraction(r["within_num"],r["within_den"]))
    cost=all(result[p]["passes"]<=result[p]["rule_passes"]for p in ("joint","location"))
    core=gain("joint") and gain("common",0)and gain("novel",0)
    place=gain("location")
    choice=dict(actor=a,seed=i,verified=verified,core=int(core),location=int(place),cost=int(cost),
                complete=int(verified and not gru and core and cost and place))
    return allot,curves,choice


def all_panels():
    items=defaultdict(list)
    data=defaultdict(dict)
    masks={}
    for v in rows("decision"):
        assert masks.setdefault(key(v),v["replay"])==v["replay"]
    for v in rows("items"):
        if v["panel"]in PANELS:items[key(v)].append(v)
    for r in rows("read"):
        g=data[key(r)]
        idx=r["idx"],r["step"]
        assert idx not in g
        g[idx]=r
    assert masks.keys()==items.keys()==data.keys()
    t=defaultdict(list)
    for u,v in sorted(items.items()):
        assert len(data[u])==1632*(1 if u[0]=="bareequalres"else 8)
        assert len({r["idx"]for r in v})==len(v)==1248
        ac,cs,z=stats(v,data[u],masks[u])
        t["allocation"].extend(ac)
        t["curve"].extend(cs)
        t["decision"].append(z)
    return t


def emit():
    import report
    t=all_panels()
    for k,v in t.items():
        for j in range(0,len(v),600):
            report.output(f"relaytrace_{k}_{j//600+1:02d}.csv",v[j:j+600])
    print("RELAYTRACE",len(t["decision"]),"writers")


if __name__=="__main__":
    assert not sys.flags.optimize
    emit()
