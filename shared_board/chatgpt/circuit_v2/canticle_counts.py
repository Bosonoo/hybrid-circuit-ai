"""CANTICLE. Public controls, prior skill tests and whole choices among three solutions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import canticle_cases as cases
from canticle_cases import ARMS
import storyfork_counts as judge
from patchwork_counts import p,g,c,rows,buckets,SETS,ORDER,totals


def conditional(tab,t,runs):
    results=buckets(t["trials"],"seed","arm","panel")
    base={(r["seed"],r["panel"]):r for r in rows("summary","storyfork")if r["arm"]=="mixed"}
    assert set(results)=={(i,a,k)for i,a in runs for k in judge.PANELS}
    for (i,a),[fit]in sorted(runs.items()):
        assert judge.pin(judge.deck(i))==judge.PINS[i-1]
        assert fit["course"]!=fit["encoded"]
        for k in judge.PANELS:
            q=results[i,a,k]
            measure=judge.total(q)
            tab["scenes"].append(dict(seed=i,arm=a,panel=k,**measure))
            if a!="linked"or (i,"random")not in runs:continue
            other=results[i,"random",k]
            old=judge.total(other)
            gain=sum(x["exact"]<y["exact"]for x,y in zip(other,q,strict=True))
            loss=sum(x["exact"]>y["exact"]for x,y in zip(other,q,strict=True))
            assert gain-loss==measure["exact"]-old["exact"]
            prior=base[i,k]
            advantage=measure["exact_all"]-old["exact_all"]
            advantage_first=measure["exact_all"]-prior["exact_all"]
            safety=not any(measure[t]for t in ("blocked","attempt","spoken"))
            cue=advantage>=12 and advantage_first>=12 and gain-loss>=24
            tab["leads"].append(dict(seed=i,panel=k,uncued=prior["exact_all"],random=old["exact_all"],
                         linked=measure["exact_all"],net=advantage,over_first=advantage_first,
                         repairs=gain,spoils=loss,cue=int(cue),safety=int(safety),passed=measure["passed"]))


def compare(t):
    groups=buckets(t["answers"],"seed","arm","panel","position")
    old=buckets(t["earlier"],"seed","arm")
    visits=buckets(t["visits"],"seed","arm","panel")
    runs=buckets(t["runs"],"seed","arm")
    baseline={(r["seed"],r["panel"]):r for r in rows("summary","patchwork")if r["arm"]=="mixed"}
    starts={r["seed"]:r for r in rows("runs","patchwork")if r["arm"]=="mixed"}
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
        if (i,"random")in runs:
            assert all(sample[k]==runs[i,"random"][0][k]for k in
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
                tab["changes"].append(dict(seed=i,panel=k,position=m,random=one["right"],linked=two["right"],
                    repairs=plus,spoils=minus,pair_gain=two["pairs"]-one["pairs"],clear=safe,
                    maintained=two["later"]-two["direct"],joint=two["full"]))
    conditional(tab,t,runs)
    return tab


def verify():
    t={k:list(rows(k,"canticle"))for k in ("runs","curve","earlier","visits","answers","trials")}
    actual=compare(t)
    for k,v in actual.items():
        assert v==list(rows(k,"canticle")),k
    curves=buckets(t["curve"],"seed","arm")
    for r in t["runs"]:
        i,a=r["seed"],r["arm"]
        v=curves[i,a]
        assert [x["j"]for x in v]==list(range(1,641))
        assert sum(x["live"]for x in v)==r["observed"]
        assert sum(x["ticks"]for x in v)==r["padded"]
        assert all(x["precise"]<=x["marked"]<x["pieces"]and x["prompt"]<=x["pieces"]for x in v)
        if (i,"random") in curves:
            assert all(x[k]==y[k]for x,y in zip(v,curves[i,"random"],strict=True)for k in
                       ("j","ticks","marked","pieces"))
    print("CANTICLE",len(t["runs"]),"fits",len(t["answers"]),"exchange rows",
          len(t["visits"]),"branched visits",len(t["earlier"]),"old visits")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
