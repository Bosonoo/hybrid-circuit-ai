"""FARTHREAD. Verified speech, interventions, reversals, earlier skills, preservation."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from farthread_counts import PORTS
from farthread_cases import KINDS,PAIRED
import patchwork_counts as g
from patchwork_thresholds import prior

CHECK=("normal","pair","target")


def sum_answers(group):
    assert len(group)==48
    pair=[x["right"]*y["right"]for x,y in zip(group[::2],group[1::2],strict=True)]
    info={t:sum(r[t]for r in group)for t in ("said","attempt","right","bad","limited")}
    return dict(**info,pairs=sum(pair))


def harmful(r):
    return r["wrong"]+r["raw"]+r["intro_error"]+r["incoming"]+r["bad"]


def totals(public):
    runs=buckets(public["runs"],"seed","arm")
    bridge=buckets(public["bridged"],"seed","arm","position")
    exams=buckets(public["visits"],"seed","arm","panel")
    old=buckets(public["earlier"],"seed","arm")
    ordinary=buckets(public["answers"],"seed","arm","panel","position")
    sets=[("earlier",old,()),("answers",ordinary,("panel","position")),("visits",exams,("panel",))]
    for name,source,labels in sets:
        for row in rows(name,"patchwork"):
            if row["arm"]=="mixed"and (row["seed"],"parent")in runs:
                source[row["seed"],"parent",*(row[k]for k in labels)].append(row)
    report=defaultdict(list)
    assert runs and len(runs)%3==0
    sites=buckets(rows("sites","farthread"),"seed","arm","panel","j")
    fits=buckets(rows("fits","farthread"),"seed","arm")
    assert len(bridge)==len(runs)*3 and len(ordinary)==len(runs)*6
    assert len(exams)==len(runs)*5 and len(old)==len(runs)
    for i in sorted({k[0]for k in runs}):
        performance={}
        for arm in PORTS:
            run,=runs[i,arm]
            parent,=fits[i,arm]
            assert run["writer"]==parent["writer"]and run["weights"]==parent["model"]
            assert run["neutral"]==runs[i,"parent"][0]["neutral"]and run["coefficients"]==parent["total"]
            tag=dict(seed=i,arm=arm)
            for check in CHECK:
                group=bridge[i,arm,check]
                assert [r["j"]for r in group]==list(range(48))
                score=sum_answers(group)
                report["support"].append(dict(**tag,diagnostic=check,**score))
                for j in range(0,48,2):
                    site,=sites[i,arm,"bridged",j]
                    f,r=group[j:j+2]
                    report["cross"].append(dict(**tag,diagnostic=check,j=j,
                        rank=site["reversed"],all_top=site["score"],projected=site["address"],
                        said=f["said"]*r["said"],both=f["right"]*r["right"]))
                if check=="normal":performance[arm]=score
            prior_ok=True
            for k in g.c.PANELS:
                here=g.g.total(exams[i,arm,k])
                base=g.g.total(exams[i,"parent",k])
                lost=base["all_ok"]-here["all_ok"]
                kept=int(prior(here) and all(here[t]<=base[t]for t in ("bad","unsafe","unwanted")))
                prior_ok=prior_ok and bool(kept)
                report["summary"].append(dict(**tag,panel=k,**here,lost=lost,previous=kept))
            past=old[i,arm]
            assert [r["j"]for r in past]==list(range(192))
            for (kind,),v in [(("all",),past),*sorted(buckets(past,"kind").items())]:
                stats={k:sum(r[k]for r in v)for k in ("former","now","previous_unsafe","unsafe","raw_unsafe","blocked")}
                kept=100*(stats["former"]-stats["now"])<=2*len(v)and not stats["raw_unsafe"]and not stats["blocked"]
                prior_ok=prior_ok and kept
                report["retention"].append(dict(**tag,kind=kind,n=len(v),**stats,kept=int(kept)))
            easy=True
            same=True
            safe=True
            for panel in g.SETS:
                for pos in g.ORDER:
                    sample=ordinary[i,arm,panel,pos]
                    base=ordinary[i,"parent",panel,pos]
                    assert [r["j"]for r in sample]==[r["j"]for r in base]==list(range(120))
                    win=sum(y["right"]>x["right"]for x,y in zip(base,sample,strict=True))
                    drop=sum(y["right"]<x["right"]for x,y in zip(base,sample,strict=True))
                    safe=safe and all(harmful(y)<=harmful(x)for x,y in zip(base,sample,strict=True))
                    same=same and drop-win<=3
                    for (kind,),subset in [(("all",),sample),*sorted(buckets(sample,"kind").items())]:
                        marks=g.totals(subset)
                        report["exchanges"].append(dict(**tag,panel=panel,position=pos,kind=kind,**marks))
                        if pos=="cold"and kind in ("choose","side"):easy=easy and marks["pairs"]>=6
                        if kind=="all":
                            report["changes"].append(dict(**tag,panel=panel,position=pos,gained=win,spoiled=drop,
                                right=marks["right"],pairs=marks["pairs"],unsafe=harmful(marks)))
                        if harmful(marks):prior_ok=False
            if arm=="long":
                score=performance[arm]
                gain=min(score["pairs"]-performance[other]["pairs"]for other in ("parent","local"))
                primary=score["pairs"]>=16 and gain>=8 and easy
                require=primary and same and safe and not score["bad"]and prior_ok
                report["decision"].append(dict(**tag,pairs=score["pairs"],minimum_gain=gain,short=int(easy),
                    held=int(same),safe=int(safe),prior=int(prior_ok),primary=int(primary),necessary=int(require)))
    return report


def verify():
    t={k:list(rows(k,"farthread"))for k in ("runs","earlier","visits","answers","bridged")}
    report=totals(t)
    for k,v in report.items():assert list(rows(k,"farthread"))==v,k
    print("FARTHREAD",len(t["runs"]),"replayed actors",len(t["bridged"]),"Bridged response trials",
          sum(q["necessary"]for q in report["decision"]),"starts meeting necessary conditions")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
