"""Verify optical sharing results. Timing decisions require the full audit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from staging_scores import choice


def cpu_rows(root):
    items=report.read(root/"one_view.json")
    assert set(items["models"])=={k+str(i) for k in ("roundtrip","folio") for i in (1,2,3)}
    claim=report.read(root/"settings.json")
    assert not (claim["os_input"] or claim["usd"] or claim["updates"])
    rows=[]
    initial={}
    for label in items["models"]:
        info=report.read(root/(label+".json"))
        source=report.read(Path(info["checkpoint"]).parent/(info["stage"]+".json"))
        assert source["verified"] and source["sha256"]==info["sha256"] and info["identical"]
        assert label==info["stage"]+str(info["seed"])
        assert len(info["rows"])==26
        for i,row in enumerate(info["rows"]):
            assert i==row["i"] and row["tensors"]>50
            assert (row["first"],row["shared"])==((3,1) if row["wide"] else (0,0))
            assert initial.setdefault(i,row["input"])==row["input"]
            rows.append(dict(run=root.name,**report.subset(info,"checkpoint sha256 stage seed"),**row))
    return rows


def timed(root):
    meta=report.read(root/"one_view_clock.json")
    assert meta==report.read(root/"timed.json")
    assert meta["indices"]==[0,2] and meta["warm"]==64 and meta["ticks"]==3772
    assert not (meta["updates"] or meta["os_input"] or meta["usd"])
    stats=[]
    comparisons=[]
    for seed in (1,2,3):
        path=root/str(seed)
        base=report.read(path/"prior.json")
        before=report.read(Path(meta["previous"])/f"folio{seed}.json")
        assert before["identical"] and before["sha256"]==base["sha256"] and base["seed"]==seed
        valid=report.read(path/"audit.json")
        assert base["bytes_equal"] and base["setup_checked"]==10
        assert valid["ticks"]==3836 and valid["identical"] and valid["tensors"]*10==3836*base["tensors"]
        pair=([],[])
        for n,arm in enumerate(("base","shared","shared","base")):
            item=report.read(path/f"time_{n}.json")
            assert item["arm"]==arm and item["order"]==n and item["seed"]==seed
            assert item["result"]==valid["result"] and len(item["result"])==2
            for scope,measures in item["latency"].items():
                assert measures["n"]==3772 and 0<=measures["over40"]<=measures["missed"]<=3772
                stats.append(dict(run=root.name,seed=seed,sha256=base["sha256"],scope=scope,arm=arm,
                             step=n,seconds=item["seconds"],tensors=valid["tensors"],verified=valid["identical"],
                             **measures))
            pair[int(arm=="shared")].append(item["latency"]["host"]["p95"])
        comparisons.append(pair)
    selected=choice(comparisons)
    original=selected.pop("original")
    shared=selected.pop("captured")
    return stats,dict(run=root.name,original=original,shared=shared,**selected)


def emit():
    checks=[]
    speed=[]
    decisions=[]
    for p in sorted(report.DATA.glob("v2view*/one_view.json")):
        checks.extend(cpu_rows(Path(p.parent.name)))
    for p in sorted(report.DATA.glob("v2view*/one_view_clock.json")):
        rows,pick=timed(Path(p.parent.name))
        speed.extend(rows)
        decisions.append(pick)
    for label,rows in (("cpu",checks),("timing",speed),("changes",decisions)):
        if rows:
            report.output("oneview_"+label+".csv",rows)


if __name__=="__main__":
    emit()
