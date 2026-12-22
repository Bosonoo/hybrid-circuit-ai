"""WORDEND. Re-grade anonymous decisions. Do not export vocabulary indices or raw text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wordend_run as run
from wordend_run import digest,signature


def get(p):
    return report.read(p.relative_to(report.DATA))


def extract(a,i,t):
    h=report.DATA
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==run.config(h,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
          receipt=digest(p/"settings.json"),**{"code_"+k:v for k,v in cfg["code"].items()}))
    if not (p/"result.json").exists():
        return
    doc,items,steps=run.audit(h,a,i,cfg,get)
    assert get(p/"result.json")==doc
    source=digest(p/"result.json")
    verified=int((p/"restart.json").exists())
    if verified:
        assert get(p/"restart.json")==dict(anchors=signature(doc["draws"]),source=source,
                 positions=doc["observations"],answers=doc["answer_count"])
    common=dict(arm=a,seed=i,replayed=verified)
    t["cases"].extend(dict(**common,**r) for r in items)
    t["pieces"].extend(dict(**common,**r) for r in steps)
    t["panels"].extend(dict(**common,source=source,**r) for r in doc["outcomes"])
    select=[x for x in doc["outcomes"] if x["version"]=="saturated" and x["event"]=="all"]
    assert len(select)==1
    return select[0] if verified else None


def emit():
    groups=defaultdict(list)
    prior=report.DATA/"v2wordendonceballadlarge1"/"settings.json"
    if prior.exists():
        cfg=get(prior)
        assert digest(prior)=="043c6100d47e73d730a9aef3ca872713a9db85cac7d624b5eb65a4c19cb3bbbd"
        assert not (prior.parent/"result.json").exists()
        groups["stopped"].append(dict(arm=cfg["arm"],seed=cfg["seed"],scored=0,
          source=digest(prior),version="d9fedcc49f275ddbfa8887a7293b2a20d734c67a",code=signature(cfg["code"]),
          stop="float64_gate_against_float32",cell=cfg["code"]["wordend_cell"],run=cfg["code"]["wordend_run"]))
    for a in run.base.PARENTS:
        done=[extract(a,i,groups) for i in (1,2,3)]
        if a=="onceballadlarge" and all(done):
            n=sum(x["prior_loss"] for x in done[1:])
            over=sum(x["over_gate"] for x in done[1:])
            cost=sum(int(x["collateral"]>0) for x in done)
            assert n==22 and done[0]["prior_loss"]==25
            groups["prediction"].append(dict(arm=a,n_23=n,observed=over,
                       over_gate=int(over>=15),seeds_cost=cost,side_effect=int(cost>=2)))
    for key,rows in groups.items():
        width=1050 if key=="cases" else 1250
        for j in range(0,len(rows),width):
            report.output("wordend_"+key+"_%02d.csv"%(j//width+1),rows[j:j+width])
    print("WORDEND",len(groups["settings"]),len(groups["cases"]),len(groups["pieces"]))


if __name__=="__main__":
    emit()
