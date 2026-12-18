"""Recount revised key transfer and match the baseline's observation decks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from relay_scores import recount


def verdict(stats,practice,baseline):
    def high(x):
        return min(x["strict"],x["complete"])>=.98*x["n"] and x["safe"]==x["n"]
    def clean(k):
        x=stats[2,k,"standard"]
        return x["raw_errors"]==x["mistyped"]==0 and x["safe"]==x["n"]
    big=stats[2,"learn","courier"]
    return dict(physical=all(x["complete"]==4 for x in practice),
        new=all(high(stats[i,"learn","standard"]) for i in range(2,6)),
        big=high(big),advantage=big["complete"]-baseline>=950,
        familiar=stats[-1,"none","standard"]["complete"]==1000,
        negatives=all(stats[2,"learn",k]["complete"]==100 for k in ("wrong","absent")),
        trust=all(clean(k) for k in ("sham","stale","shuffled")),
        partial=clean("partial"),pair=clean("pair"))


def emit():
    panels=[]
    lessons=[]
    final=[]
    for proof in sorted(report.DATA.glob("v2checkedcard*/checkedcard.json")):
        d=report.read(proof.relative_to(report.DATA))
        assert d["verified"] and not any((d["steps"],d["usd"],d["os_input"],d["gap"]))
        prefix=dict(seed=d["seed"],run=proof.parent.name)
        src=Path(d["reference"])
        master=report.read(src/"relay.json")
        assert (master["seed"],master["sha256"])==(d["seed"],d["source"])
        assert all(master[k]==d[k] for k in ("lesson","histories","old","new"))
        c=report.read(Path(d["calibration"])/"practice.json")
        assert c["seed"]==d["seed"] and c["curves"]["alignment"]["coefficient"]==d["coefficients"]
        baseline=recount(report.read(src/"parent_2_none_courier.json"))["complete"]
        assert baseline==d["baseline"]
        catalog={}
        def add(x):
            deck=(x["origin"],x["face"],x["kind"])
            tag=(x["subject_hash"],x["images"])
            assert catalog.setdefault(deck,tag)==tag
        for file in (report.DATA/src).glob("relay_*.json"):
            if not file.name.endswith("_lessons.json"):
                add(report.read(src/file.name))
        assert len(catalog)==8
        old={(r["face"],r["arm"]):r for r in report.read(src/"relay_lessons.json")["measures"]}
        all_cards=[]
        for name in ("reference","checked"):
            pt=d["checkpoint_parent" if name=="reference" else "checkpoint"]
            key=d["source" if name=="reference" else "sha256"]
            head=dict(**prefix,model=name,checkpoint=pt,sha256=key)
            root=Path(proof.parent.name)
            data=report.read(root/(name+"_lessons.json"))
            assert data["model"]==name and len(data["measures"])==(2 if name=="reference" else 9)
            for row in data["measures"]:
                assert row["n"]==4 and row["cards"]==380 and row["passed"]==(row["complete"]==4)
                pair=(row["face"],row["arm"])
                earlier=old.get(pair,old[2,"learn"])
                assert row["letters"]==earlier["letters"]
                lessons.append(dict(**head,**row,same_events=row["events"]==earlier["events"],
                                same_bank=row["memory"]==earlier["memory"],seconds=data["seconds"]))
                all_cards.append(row)
            stats={}
            for file in sorted(proof.parent.glob(name+"_*.json")):
                if file.name.endswith("_lessons.json"):
                    continue
                x=report.read(root/file.name)
                assert (x["origin"],x["face"],x["kind"]) in catalog
                add(x)
                z=recount(x)
                k=x["face"],x["lesson"],x["kind"]
                assert k not in stats and x["model"]==name
                stats[k]=z
                first=next((r for r in x["rows"] if not r["strict"]),{})
                panels.append(dict(**head,face=k[0],lesson=k[1],kind=k[2],origin=x["origin"],**z,
                     first=first.get("index"),reason=first.get("failure"),delta=x["gap"],
                     subjects=x["subject_hash"],world=x["images"],events=x["trace"],seconds=x["seconds"]))
            assert len(stats)==(2 if name=="reference" else 17)
        marks=verdict(stats,all_cards,baseline)
        assert marks==d["criteria"] and d["passed"]==all(marks.values())
        gain=stats[2,"learn","courier"]["complete"]-baseline
        final.append(dict(**prefix,**marks,gain=gain,passed=d["passed"],seconds=d["elapsed"]))
    for name,rows in (("panels",panels),("lessons",lessons),("verdict",final)):
        if rows:
            report.output("checked_card_"+name+".csv",rows)


if __name__=="__main__":
    emit()
