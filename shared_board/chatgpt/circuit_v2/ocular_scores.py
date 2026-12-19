"""Recompute key choices from voltages and score all four focus positions jointly."""
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


SITES=("away","border","interior","random")
METHODS=("fixed","spatial","ocular")


def finger(row):
    assert len(row)==3 and all(0<=z<=1. for z in row) and abs(sum(row)-1.)<1.e-5
    return 1 if row[1]>=.65 else 2 if row[2]>=.65 else 0


def counts(d,method,site):
    n=d["n"]
    cases=[r for r in d["entries"] if r["position"]==site]
    assert len(cases)==4 and {r["focus"] for r in cases}==set(range(4))
    live=[True]*n
    wrong=absent=0
    for p in cases:
        assert len(p["signals"])==len(p["wanted"])==n
        for i,(y,currents) in enumerate(zip(p["wanted"],p["signals"],strict=True)):
            assert len(currents)==3 and ((y in [1,2]) if d["kind"]==0 else y==0)
            pulse=finger(currents[METHODS.index(method)])
            live[i]&=pulse==y
            wrong+=int(pulse>0 and pulse!=y)
            absent+=int(not pulse and pulse!=y)
    if d["kind"]==0:
        assert all(sum(e["wanted"][i]==2 for e in cases)==1 for i in range(n))
    return dict(n=n,whole=sum(live),wrong=wrong,no_edge=absent)


def summarize(seed,groups):
    rows=[]
    for (tag,position,hard,valid),pair in sorted(groups.items()):
        n=sum(q["n"] for q in pair)
        whole=sum(q["whole"] for q in pair)
        wrong=sum(q["wrong"] for q in pair)
        assert n==(256 if valid else 1024)
        floor=.95 if hard else .99
        passed=not wrong and whole>=n*(floor if valid else 1.)
        rows.append(dict(seed=seed,method=tag,site=position,dim=hard,valid=valid,n=n,
            whole=whole,wrong=wrong,no_edge=sum(q["no_edge"] for q in pair),passed=passed))
    return rows


def emit():
    summaries=[]
    events=[]
    data=[]
    shared={}
    leads=[]
    for path in sorted(report.DATA.glob("v2ocular?/ocular.json")):
        meta=report.read(path.relative_to(report.DATA))
        seed=meta["seed"]
        assert not (meta["updates"] or meta["os_input"] or meta["usd"])
        assert meta["activation"]==.65 and tuple(meta["sites"])==SITES and tuple(meta["order"])==METHODS
        assert meta["sha256"]==hashlib.sha256((report.DATA/meta["checkpoint"]).read_bytes()).hexdigest()
        assert meta["origins"]==[23600183,23650421] and len(set(meta["panels"]))==20
        groups=defaultdict(list)
        root=Path(path.parent.name)
        for key in meta["panels"]:
            p=report.read(root/(key+".json"))
            assert p["n"]==128 and p["origin"] in meta["origins"] and p["kind"] in range(5)
            for r in p["entries"]:
                proof=(r["case"],r["cursor"],r["wanted"])
                assert shared.setdefault((key,r["position"],r["focus"]),proof)==proof
            for method in METHODS:
                for site in SITES:
                    d=counts(p,method,site)
                    data.append(dict(seed=seed,mode=key,method=method,site=site,**d))
                    groups[(method,site,p["hard"],p["kind"]==0)].append(d)
        summary=summarize(seed,groups)
        summaries.extend(summary)
        old=report.read(root/"actual.json")
        for kind,row in old.items():
            assert row["wanted"]==1 and (row["panel"],row["i"])==(1,7)
            assert row["cursor"]==([41,104] if kind=="original" else [41,50])
            for m in METHODS:
                events.append(dict(seed=seed,site=kind,method=m,tab=row[m][1],enter=row[m][2],
                                   edge=finger(row[m]),right=finger(row[m])==row["wanted"]))
        actual=all(finger(q["ocular"])==q["wanted"] for q in old.values())
        keep=lambda tag,away:sum(r["whole"] for r in summary if r["method"]==tag and (r["site"]=="away")==away)
        extra=keep("ocular",False)-keep("spatial",False)
        clear=keep("ocular",True)-keep("spatial",True)
        good=all(r["passed"] for r in summary if r["method"]=="ocular")
        leads.append(dict(seed=seed,original=actual,occluded_gain=extra,visible_gain=clear,thresholds=good,
                          passed=good and extra>0 and clear>=0 and actual))
    if summaries:
        for label,rows in (("summary",summaries),("panels",data),("actual",events),("decision",leads)):
            report.output("ocular_"+label+".csv",rows)


if __name__=="__main__":
    emit()
