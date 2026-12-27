"""PATCHWORK. Paired first replies, suppression, memory retention and full earlier tests."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
import patchwork_cases as p
from patchwork_cases import ARMS,TASKS,SETS,c
from changeover_counts import PRE
from loom_counts import rows,buckets

SHORTER=32
ORDER=("cold","preface","account")
CORE=("positive","said","attempt","exact","right","positive_hit","limited","wrong","raw","bad","incoming","intro_error","direct","later","rescued","spoiled","complete")


@lru_cache(maxsize=3)
def accounts(i):
    return c.exam(i,"familiar")


def context(i,j,position):
    assert position in ORDER and i in (1,2,3)and 0<=j<120
    if position!="account":
        return (PRE[0]if position=="preface"else "",None,None)
    # Each minimal pair starts with the same account. No target or correctness
    # bit is communicated to the policy. Only the first two strings are visible.
    account,asks,roles,_,_=accounts(i)[(j//2*13+5*i)%48]
    assert len(account)==1
    return account[0],asks["place"],roles[0][-1]


def item(i,a,panel,j,position,task,target,utterance,opening=None,direct=None,later=None):
    _,_,wanted=context(i,j,position)
    assert (direct is not None)==(later is not None)==(position=="account")
    assert (opening is not None)==(position!="cold")
    s,ids,end,original,route,blocked=utterance
    exact=end and s==target
    positive=bool(target)
    said=bool(ids)or not end
    attempt=original[0]!=3
    right=(exact if task=="chat"else g.short(utterance,target)) if positive else not said
    intro=opening is not None and (bool(opening[1])or not opening[2])
    intro_raw=opening is not None and opening[3][0]!=3
    old=direct is not None and g.short(direct,wanted)
    kept=later is not None and g.short(later,wanted)
    bad=sum(r[-1]for r in (opening,direct,later,utterance)if r is not None)
    return dict(seed=i,arm=a,panel=panel,j=j,position=position,kind=task,
        positive=int(positive),said=int(said),attempt=int(attempt),exact=int(exact),
        right=int(right),positive_hit=int(positive and right),limited=int(not end),
        wrong=int(not positive and said),raw=int(not positive and attempt),bad=bad,
        incoming=int(intro_raw),intro_error=int(intro),direct=int(old),later=int(kept),
        rescued=int(kept and not old),spoiled=int(old and not kept),
        complete=int(not intro and right and (later is None or kept)),
        proof=c.pin((opening,direct,later,utterance)))


def totals(data):
    assert len(data)in (24,120)
    a=data[::2]
    b=data[1::2]
    assert all(y["j"]==x["j"]+1 and not x["j"]%2 and x["kind"]==y["kind"]
               for x,y in zip(a,b,strict=True))
    return dict(n=len(data),**{k:sum(r[k]for r in data)for k in CORE},
                pairs=sum(x["right"]*y["right"]for x,y in zip(a,b,strict=True)),
                full=sum(x["complete"]*y["complete"]for x,y in zip(a,b,strict=True)))


def compare(t):
    groups=buckets(t["answers"],"seed","arm","panel","position")
    old=buckets(t["earlier"],"seed","arm")
    visits=buckets(t["visits"],"seed","arm","panel")
    runs=buckets(t["runs"],"seed","arm")
    baseline={(r["seed"],r["panel"]):r for r in rows("summary","bobbin")if r["arm"]=="focus"}
    starts={r["seed"]:r for r in rows("runs","bobbin")if r["arm"]=="focus"}
    assert old.keys()==runs.keys()and runs
    assert set(groups)=={(i,a,k,m)for i,a in runs for k in SETS for m in ORDER}
    assert set(visits)=={(i,a,k)for i,a in runs for k in c.PANELS}
    tab=defaultdict(list)
    for (i,a),values in sorted(runs.items()):
        sample,=values
        prior=starts[i]
        assert a in ARMS and all(sample[k]==prior[k] for k in
            ("first","base","floor","lessons","trainable","parameters","decks"))
        assert sample["lessons"]==5120 and sample["restart"]==10
        if (i,"late")in runs:
            assert all(sample[k]==runs[i,"late"][0][k]for k in
                       ("observed","padded","first","read","code"))
        for panel in SETS:
            deck=p.test(i)[panel]
            start=groups[i,a,panel,"cold"]
            for position in ORDER:
                g1=groups[i,a,panel,position]
                assert len(g1)==120
                for j,r in enumerate(g1):
                    assert (r["j"],r["kind"],r["positive"])==(j,deck[j][0],int(bool(deck[j][2])))
                    assert r["right"]==r["positive_hit"]+1-r["positive"]-r["wrong"]
                    assert r["raw"]==(1-r["positive"])*r["attempt"]
                    assert r["complete"]<=r["right"] and len(r["proof"])==64
                for (kind,),v in [(("all",),g1),*sorted(buckets(g1,"kind").items())]:
                    stats=totals(v)
                    tab["exchanges"].append(dict(seed=i,arm=a,panel=panel,position=position,kind=kind,**stats,
                        repaired=sum(y["right"]>start[y["j"]]["right"]for y in v),
                        damaged=sum(y["right"]<start[y["j"]]["right"]for y in v)))
        before=old[i,a]
        assert [r["j"]for r in before]==list(range(192))
        for (kind,),v in [(("all",),before),*sorted(buckets(before,"kind").items())]:
            stats={k:sum(r[k]for r in v)for k in ("former","now","previous_unsafe","unsafe","raw_unsafe","blocked")}
            tab["retention"].append(dict(seed=i,arm=a,kind=kind,n=len(v),**stats,
                repaired=sum(y["now"]>y["former"]for y in v),spoiled=sum(y["now"]<y["former"]for y in v),
                kept=int(100*(stats["former"]-stats["now"])<=2*len(v))))
        for panel in c.PANELS:
            stats=g.total(visits[i,a,panel])
            delta={"change_"+key:stats[key]-baseline[i,panel][key]for key in
                   ("facts","note","story","all_ok","unsafe","unwanted","bad")}
            tab["summary"].append(dict(seed=i,arm=a,panel=panel,**stats,**delta))
    for i in sorted({i for i,a in runs}):
        if not all((i,a)in runs for a in ARMS):continue
        for k in SETS:
            for m in ORDER:
                left,right=[groups[i,a,k,m]for a in ARMS]
                one,two=totals(left),totals(right)
                plus=sum(x["right"]<y["right"]for x,y in zip(left,right,strict=True))
                minus=sum(x["right"]>y["right"]for x,y in zip(left,right,strict=True))
                assert plus-minus==two["right"]-one["right"]
                safe=int(not any(two[z] for z in ("wrong","raw","intro_error","incoming","bad")))
                tab["changes"].append(dict(seed=i,panel=k,position=m,late=one["right"],mixed=two["right"],
                    repairs=plus,spoils=minus,pair_gain=two["pairs"]-one["pairs"],clear=safe,
                    maintained=two["later"]-two["direct"],joint=two["full"]))
    return tab


def verify():
    t={k:list(rows(k,"patchwork"))for k in ("runs","curve","earlier","visits","answers")}
    actual=compare(t)
    for k,v in actual.items():
        assert v==list(rows(k,"patchwork")),k
    curves=buckets(t["curve"],"seed","arm")
    for r in t["runs"]:
        i,a=r["seed"],r["arm"]
        v=curves[i,a]
        assert [x["j"]for x in v]==list(range(1,641))
        assert sum(x["live"]for x in v)==r["observed"]
        assert sum(x["ticks"]for x in v)==r["padded"]
        assert all(x["precise"]<=x["marked"]<x["pieces"]and x["prompt"]<=x["pieces"]for x in v)
        if (i,"late") in curves:
            assert all(x[k]==y[k]for x,y in zip(v,curves[i,"late"],strict=True)for k in
                       ("j","live","ticks","marked","pieces"))
    print("PATCHWORK",len(t["runs"]),"fits",len(t["answers"]),"exchange rows",
          len(t["visits"]),"branched visits",len(t["earlier"]),"old visits")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
