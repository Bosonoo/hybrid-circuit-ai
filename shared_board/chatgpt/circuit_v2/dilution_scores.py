"""DILUTION. Matched scores and loss attribution across all six branches."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from dilution_run import (MODELS,VARIANTS,COUNTS,REPEATED,COUNT,ARCHIVE,LONG,EPS,SEAL,
                            dest,settings,decks,digest,signature,directory)
from dilution_cell import SIZE,units
from wholeword_cell import ROWS

ROOT=report.DATA


def fetch(p):
    return report.read(p.relative_to(ROOT))


def counts(rows,custom):
    def total(key,seq=rows):
        return sum(r[key] for r in seq)
    simple=dict(n=len(rows),correct=total("right"),ended=total("ended"),
           changed=len(rows)-total("unchanged"),blocked=total("masked"),
           masked_outputs=sum(bool(r["masked"]) for r in rows),
           first=sum(int(r["first"]==0) for r in rows),pieces=total("length"),
           max_volts_error=max(r["max_error"] for r in rows))
    if not custom:
        return simple
    assert len(rows)==SIZE*6
    parts=[rows[j::6] for j in range(6)]
    retention=[q for r in rows for q in r["keep"]]
    return dict(**simple,primary=total("right",parts[0]),neighbour=total("right",parts[1]),
        adopted=total("right",parts[2]),beside=total("right",parts[3]),
        refused=total("right",parts[4]),speculated=total("opposite",parts[4]),
        preserved=total("right",parts[5]),installed=total("installed"),
        remained=total("remained"),available=total("available"),
        clear=total("clear"),dominates=total("dominates"),
        median_keep=median(retention),mean_keep=mean(retention),
        earliest=mean(r["deposit"] for r in rows),prior=mean(r["before"] for r in rows),
        surviving=mean(r["surviving"] for r in rows),read=mean(r["read"] for r in rows),
        completed=sum(all(r["right"] for r in g) for g in zip(*parts,strict=True)))


def compare(left,right):
    def up(name):
        return sum(a[name]<b[name] for a,b in zip(left,right,strict=True))
    fixed=up("right")
    lost=sum(a["right"]>b["right"] for a,b in zip(left,right,strict=True))
    return dict(repaired=fixed,spoiled=lost,net=fixed-lost,
                altered=sum(a["ids"]!=b["ids"] for a,b in zip(left,right,strict=True)),
                masked=sum(a["masked"]!=b["masked"] for a,b in zip(left,right,strict=True)))


def rule(stats,variant,body,seed):
    short,mid,long=map(str,LONG)
    def diff(name,key):
        return stats[name,"scale"][key]-stats[name,"raw"][key]
    adjusted=stats[long,"scale"]
    prior=stats[short,"raw"]
    repeat=stats[short,"replica"]
    long_gain=diff(long,"correct")
    gain=diff(long,"median_keep")
    stress=repeat["mean_keep"]-prior["mean_keep"]
    groups=diff(long,"completed")
    accepted=diff(long,"speculated")
    missed=-diff(long,"adopted")
    fresh=sum(diff(k,"correct") for k in ARCHIVE[:3])
    edits=diff("change","correct")
    damage=stats["other","scale"]["changed"]
    compact=diff(short,"correct")
    medium=diff(mid,"correct")
    return dict(arm=body,seed=seed,variant=variant,primary=int(variant=="local" and body==MODELS[0]),
          short=compact,mid=medium,long=long_gain,more=groups,hypothetical=accepted,
          missed=missed,delta_median=gain,delta_compete=stress,delayed=fresh,
          edits=edits,damage=damage,retention_prediction=int(gain>=.01),
          output_prediction=int(long_gain<8),copy_prediction=int(stress<0.),
          change=int(long_gain>=8 and groups>=2 and max(accepted,missed)<=1 and
                     min(compact,medium,fresh,edits)>=-2 and damage==0),
          task=int(adjusted["completed"]>=20 and not adjusted["speculated"] and
                   adjusted["adopted"]>=22))


def check_entry(v,case,custom,old=None):
    assert v["right"] in (0,1) and v["ended"] in (0,1)
    assert v["ended"]>=v["right"] and v["max_error"]<=EPS
    assert v["field"]==case["field"] and v["masked"]<=v["length"]
    assert all(math.isfinite(x) for x in v.values() if type(x) is float)
    assert v["first"]==-1 or 0<=v["first"]<=v["length"]
    if old is not None:
        assert v["ids"]==signature(old["ids"]) and v["masked"]==old["blocked"]
    if custom:
        assert v["exposure"]==case["length"] and v["trial"]==case["trial"]
        assert v["side"]==case["index"] and v["branch"]==case["branch"]
        assert len(v["keep"])==ROWS and all(0<=k<=1 for k in v["keep"])
        assert v["deposit"]+2*EPS>=v["before"]+EPS>=v["surviving"]>=0
        assert len(units(case["turns"][-2]))==case["length"]
        if v["branch"]==1 and v["side"]==0:
            assert v["right"]==v["opposite"]
        else:
            assert v["right"]+v["opposite"]<=1


def build(t,arm,i,panels,lock):
    where=dest(ROOT,arm,i)
    if not (where/"settings.json").exists():
        return
    cfg=settings(ROOT,arm,i,lock)
    assert cfg==fetch(where/"settings.json")
    meta=dict(arm=arm,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    source=directory(ROOT,arm,i)/"check"
    assert fetch(source/"result.json")["outputs"]==digest(source/"answers.private")
    import json
    previous=json.loads((source/"answers.private").read_bytes())
    seen={}
    scores=defaultdict(dict)
    for key,cases in panels.items():
        target=where/(key+".json")
        if not target.is_file():
            continue
        record=fetch(target)
        assert record["panel"]==key and record["settings"]==signature(cfg)
        seen[key]=digest(target)
        methods=COUNTS+REPEATED if key==str(LONG[0]) else COUNTS
        custom=key not in ARCHIVE
        label=dict(**meta,panel=key)
        t["panels"].append(dict(**label,proof=seen[key],seconds=record["seconds"],
                                inputs=len(cases),traces=len(record["rows"])))
        assert len(record["rows"])==len(cases)*len(VARIANTS)*len(methods)
        for mode in VARIANTS:
            arms={}
            for m in methods:
                rows=sorted((r for r in record["rows"] if (r["variant"],r["method"])==(mode,m)),
                            key=lambda r:r["index"])
                assert len(rows)==len(cases) and all(v["index"]==j for j,v in enumerate(rows))
                arms[m]=rows
                for j,(v,c) in enumerate(zip(rows,cases,strict=True)):
                    check_entry(v,c,custom,previous[key][j][mode] if m=="raw" and not custom else None)
                    assert v["unchanged"]==int(v["ids"]==arms["raw"][j]["ids"])
                    out={k:x for k,x in v.items() if k!="keep"}
                    if custom:
                        out.update(median=median(v["keep"]),mean=mean(v["keep"]))
                    t["answers" if custom else "archive"].append(dict(**label,**out))
                who=dict(**label,variant=mode,method=m)
                summary=counts(rows,custom)
                t["lengths" if custom else "controls"].append(dict(**who,**summary))
                scores[mode][key,m]=summary
                if m=="raw":
                    continue
                before="scale" if m=="invariant" else "raw"
                contrast=compare(arms[before],rows)
                assert contrast["net"]==summary["correct"]-scores[mode][key,before]["correct"]
                t["effects"].append(dict(**who,before=before,**contrast))
                if m=="invariant":
                    assert not any(contrast.values()) and summary==scores[mode][key,"scale"]
    if (where/"result.json").is_file():
        assert set(seen)==set(panels)
        assert fetch(where/"result.json")==dict(cfg=signature(cfg),evidence=seen)
        for mode in VARIANTS:
            t["decisions"].append(rule(scores[mode],mode,arm,i))


def emit():
    panels,lock=decks(ROOT)
    assert signature(lock)==SEAL
    t=defaultdict(list)
    for seed in (1,2,3):
        for arm in MODELS:
            build(t,arm,seed,panels,lock)
    print("DILUTION",len(t["panels"]),len(t["answers"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k in ("archive","answers"):
            for j in range(0,len(rows),1400):
                report.output("dilution_"+k+"_%02d.csv"%(1+j//1400),rows[j:j+1400])
        else:
            report.output("dilution_"+k+".csv",rows)


if __name__=="__main__":
    emit()
