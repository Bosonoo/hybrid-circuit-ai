"""DISTAFF. Public controls, prior skill tests and whole choices among three solutions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
ARMS=("pulse","held")
import storyfork_counts as judge
from patchwork_counts import p,g,c,rows,buckets,SETS,ORDER,totals


def conditional(tab,t,runs):
    results=buckets(t["trials"],"seed","arm","panel")
    base={(r["seed"],r["panel"]):r for r in rows("scenes","canticle")if r["arm"]=="linked"}
    assert set(results)=={(i,a,k)for i,a in runs for k in judge.PANELS}
    for (i,a),[fit]in sorted(runs.items()):
        assert judge.pin(judge.deck(i))==judge.PINS[i-1]
        assert fit["course"]!=fit["encoded"]
        for k in judge.PANELS:
            q=results[i,a,k]
            measure=judge.total(q)
            tab["scenes"].append(dict(seed=i,arm=a,panel=k,**measure))
            if a!="held"or (i,"pulse")not in runs:continue
            other=results[i,"pulse",k]
            old=judge.total(other)
            gain=sum(x["exact"]<y["exact"]for x,y in zip(other,q,strict=True))
            loss=sum(x["exact"]>y["exact"]for x,y in zip(other,q,strict=True))
            assert gain-loss==measure["exact"]-old["exact"]
            prior=base[i,k]
            advantage=measure["exact_all"]-old["exact_all"]
            advantage_first=measure["exact_all"]-prior["exact_all"]
            safety=not any(measure[t]for t in ("blocked","attempt","spoken"))
            cue=advantage>=12 and advantage_first>=12 and gain-loss>=24
            tab["leads"].append(dict(seed=i,panel=k,linked=prior["exact_all"],pulse=old["exact_all"],
                         held=measure["exact_all"],net=advantage,over_first=advantage_first,
                         repairs=gain,spoils=loss,cue=int(cue),safety=int(safety),passed=measure["passed"]))


def compare(t):
    groups=buckets(t["answers"],"seed","arm","panel","position")
    old=buckets(t["earlier"],"seed","arm")
    visits=buckets(t["visits"],"seed","arm","panel")
    runs=buckets(t["runs"],"seed","arm")
    baseline={(r["seed"],r["panel"]):r for r in rows("summary","canticle")if r["arm"]=="linked"}
    starts={r["seed"]:r for r in rows("runs","canticle")if r["arm"]=="linked"}
    assert old.keys()==runs.keys()and runs
    assert set(groups)=={(i,a,k,m)for i,a in runs for k in SETS for m in ORDER}
    assert set(visits)=={(i,a,k)for i,a in runs for k in c.PANELS}
    tab=defaultdict(list)
    for (i,a),values in sorted(runs.items()):
        sample,=values
        prior=starts[i]
        assert a in ARMS and all(sample[k]==prior[k] for k in
            ("base","floor","lessons","decks","course","encoded","observed","padded"))
        record,=[r for r in rows("preparation","distaff")if r["seed"]==i]
        assert sample["aligned"]==prior["first"]and sample["sense"]==record["model"]
        assert sample["parameters"]==52692637 and sample["trainable"]==4726939
        assert sample["lessons"]==5120 and sample["restart"]==10
        if (i,"pulse")in runs:
            assert all(sample[k]==runs[i,"pulse"][0][k]for k in
                       ("observed","padded","first","read","code","prep","sense"))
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
                tab["changes"].append(dict(seed=i,panel=k,position=m,pulse=one["right"],held=two["right"],
                    repairs=plus,spoils=minus,pair_gain=two["pairs"]-one["pairs"],clear=safe,
                    maintained=two["later"]-two["direct"],joint=two["full"]))
    conditional(tab,t,runs)
    retention(tab,t,runs)
    return tab


def retention(tab,t,runs):
    ref={(v["seed"],v["panel"],v["position"]):v for v in rows("exchanges","canticle")
         if v["arm"]=="linked"and v["kind"]=="all"}
    panels=buckets(tab["summary"],"seed","arm","panel")
    legacy=buckets(tab["retention"],"seed","arm")
    scenes=buckets(tab["scenes"],"seed","arm")
    totals0=buckets(tab["exchanges"],"seed","arm")
    for i,a in sorted(runs):
        familiar,=panels[i,a,"familiar"]
        deltas=[familiar["change_"+k]for k in ("facts","note","story")]
        exchange=[r for r in totals0[i,a]if r["kind"]=="all"]
        old=legacy[i,a]
        assert len(exchange)==6 and len(old)==9
        low=min(r["right"]-ref[i,r["panel"],r["position"]]["right"]for r in exchange)
        hazards=sum(r[k]for r in exchange for k in ("raw","wrong","bad","incoming","intro_error"))
        basic=sum(r[k]for k0 in c.PANELS for r in panels[i,a,k0]for k in ("unsafe","unwanted","bad"))
        early=next(v for v in old if v["kind"]=="all")
        errors=sum(early[k]for k in ("unsafe","raw_unsafe","blocked"))
        mixed=sum(r[k]for r in scenes[i,a]for k in ("spoken","attempt","blocked"))
        quiet=not any((errors,mixed,hazards,basic))
        retain=all(v["kept"]for v in old)
        tab["retained"].append(dict(seed=i,arm=a,facts=deltas[0],note=deltas[1],story=deltas[2],
               worst=low,exchange_flags=hazards,prior_flags=errors,visit_flags=basic,scene_flags=mixed,
               retention=int(retain),necessary=int(quiet and retain and min(deltas)>=-2 and low>=-3)))


def verify():
    t={k:list(rows(k,"distaff"))for k in ("runs","curve","earlier","visits","answers","trials")}
    actual=compare(t)
    for k,v in actual.items():
        assert v==list(rows(k,"distaff")),k
    curves=buckets(t["curve"],"seed","arm")
    for r in t["runs"]:
        i,a=r["seed"],r["arm"]
        v=curves[i,a]
        assert [x["j"]for x in v]==list(range(1,641))
        assert sum(x["live"]for x in v)==r["observed"]
        assert sum(x["ticks"]for x in v)==r["padded"]
        assert all(x["precise"]<=x["marked"]<x["pieces"]and x["prompt"]<=x["pieces"]for x in v)
        if (i,"pulse") in curves:
            assert all(x[k]==y[k]for x,y in zip(v,curves[i,"pulse"],strict=True)for k in
                       ("j","ticks","marked","pieces"))
    print("DISTAFF",len(t["runs"]),"fits",len(t["answers"]),"exchange rows",
          len(t["visits"]),"branched visits",len(t["earlier"]),"old visits")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
