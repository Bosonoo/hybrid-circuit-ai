"""Recount starts and physical travel on stale views from private ledgers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report as r


def score_cards(d):
    rows=d["rows"]
    assert len(rows)==d["n"]==1000
    assert [row["index"] for row in rows]==list(range(1000))
    assert d["attempts"]==sum(x["proposed"]>0 for x in rows)
    assert d["proposals"]==sum(x["proposed"] for x in rows)
    assert d["moved"]==sum(x["distance"]>.001 for x in rows)
    assert abs(d["path"]-sum(x["distance"] for x in rows))<1.e-5
    for k in ("keys","buttons","applied_keys"):
        assert sum(x[k] for x in rows)==d[k]
    if d["fresh"]:
        assert d["fresh"]["complete"]==d["n"]-len(d["failures"])
    assert d["ready"]==all(not d[k] for k in ("proposals","moved","buttons","keys","applied_keys"))


def emit():
    cards=[]
    ages=[]
    motion=[]
    subjects={}
    for path in sorted(r.DATA.glob("v2rest*/settings.json")):
        root=Path(path.parent.name)
        setup=r.read(root/path.name)
        if setup.get("stage")!="rehearse_rest":
            continue
        assert not setup["os_input"] and not setup["usd"]
        for model in ("parent","rest"):
            base=dict(run=root.name,model=model,seed=setup["seed"],checkpoint_parent=setup["checkpoint_parent"])
            for k in ("fixed","free","novel"):
                p=root/f"{model}_{k}.json"
                if not (r.DATA/p).exists():
                    continue
                d=r.read(p)
                score_cards(d)
                assert subjects.setdefault(d["origin"],d["proof"])==d["proof"]
                fresh=d["fresh"] or {}
                info=dict(**base,test=k,**r.subset(d,"origin fixed proof n seconds proposals attempts moved path buttons keys applied_keys ready"),
                           **r.subset(fresh,"complete strict drops failures safe mistyped raw_errors"))
                cards.append(info)
                for age in sorted({x["age"] for x in d["rows"]}):
                    group=[q for q in d["rows"] if q["age"]==age]
                    ages.append(dict(**base,test=k,ms=age,n=len(group),moved=sum(x["travel"] for x in group),
                                  raw=sum(x["proposed"]>0 for x in group),distance=sum(x["distance"] for x in group),
                                  raw_key_trials=sum(x["keys"]>0 for x in group),key_ticks=sum(x["keys"] for x in group),
                                  applied_key_ticks=sum(x["applied_keys"] for x in group),
                                  button_or_wheel_ticks=sum(x["buttons"] for x in group)))
            for origin in setup["scenes"]:
                p=root/f"{model}_{origin}.json"
                if not (r.DATA/p).exists():
                    continue
                d=r.read(p)
                assert d["n"]==len(d["rows"])==200
                assert d["hits"]==sum(q["hit"] for q in d["rows"])
                assert d["low_hits"]==sum(q["hit"] and q["low"] for q in d["rows"])
                assert d["ordinary"]+d["low_hits"]==d["hits"]
                for k in ("unwanted","coast","unseen_starts","stale_active"):
                    assert d[k]==sum(q[k] for q in d["rows"])
                motion.append(dict(**base,**r.subset(d,"origin n hits normal ordinary faint low_hits median unwanted unseen_starts coast stale_active seconds")))
    if cards:
        r.output("rest_attempts.csv",cards)
        r.output("rest_exposures.csv",ages)
    if motion:
        r.output("rest_reach.csv",motion)


if __name__=="__main__":
    emit()
