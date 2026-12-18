"""Recount old-name retention, interventions and unrelated facts from the stored replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def results():
    sets=[]
    pairs=[]
    drift=[]
    for p in sorted(report.DATA.glob("v2recall*/recall.json")):
        q=read(p)
        parent=read((report.DATA/q["checkpoint"]).with_name(q["stage"]+".json"))
        assert parent["verified"] and parent["sha256"]==q["digest"] and parent["seed"]==q["seed"]
        assert q["fixture"]["same"]==12 and q["limit"]==80
        assert not (q["usd"] or q["os_input"] or q["updates"])
        meta=dict(run=p.parent.name,**report.subset(q,"seed checkpoint stage digest device seconds privileged"))
        names=[r["name"] for r in q["rows"] if r["test"]=="tell"]
        assert len(names)==len(set(names))==28
        lookup={}
        for b in q["panels"]:
            k=(b["part"],b["test"])
            rows=[r for r in q["rows"] if (r["part"],r["test"])==k]
            assert k not in lookup and len(rows)==b["n"]==14
            assert b["first"]==rows[0]["answer"] and b["right"]==sum(z["answer"]==z["goal"] for z in rows)
            if b["switched"] is not None:
                assert b["switched"]==sum(r["answer"]==r["alternate"] for r in rows)
            sets.append(dict(**meta,**b,known=q["known"],restored=q["restored"]))
            for z in rows:
                assert z["correct"]==(z["answer"]==z["goal"])
                pairs.append(dict(run=p.parent.name,seed=q["seed"],**z))
            lookup[k]=b
        for area in ("familiar","unfamiliar"):
            at=lambda key:lookup[area,key]
            assert at("immediate")["right"]==at("restore_all")["right"]
            if area=="familiar":
                assert at("both")["first"]==q["fixture"]["answers"][4]
                assert q["known"]==(at("exchange")["switched"]>=10 and
                              at("both")["right"]-at("erase_links")["right"]>=10)
        assert len(q["rows"])==14*len(lookup)
        for phase,x in q["change"].items():
            for k,name in enumerate(names):
                for bank in range(4):
                    drift.append(dict(run=p.parent.name,seed=q["seed"],name=name,section=phase,bank=bank,
                                      **{m:a[k][bank] for m,a in x.items()}))
    return sets,pairs,drift


def emit():
    for label,rows in zip(("panels","replies","banks"),results(),strict=True):
        if rows:
            report.output("recall_"+label+".csv",rows)


if __name__=="__main__":
    emit()
