"""First peak, optical inhibition and ordinary pointer controls."""
from collections import defaultdict

from ordered_scores import read
import report


def emit():
    controls=[]
    examples=[]
    trials=[]
    transfer=[]
    paired=[]
    probes=[]
    bank=defaultdict(dict)
    for path in sorted(report.DATA.glob("v2*/wide_chip.json")):
        q=read(path)
        assert not q["os_input"] and not q["usd"]
        for v,s in q["summary"].items():
            examples.append(dict(run=path.parent.name,seed=q["seed"],checkpoint=q["checkpoint"],arm=v,
                **report.subset(s,"pages n early moves opponent any_pair peak_voltage"),
                first_x=sorted(set(s["peak_x"])),first_y=sorted(set(s["peak_y"])),
                ties=sorted(set(s["ties"])),**q["checks"]))
    for path in sorted(report.DATA.glob("v2*/chip.json")):
        d=read(path)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        p=d["practice"]
        controls.append(dict(run=path.parent.name,**report.subset(d,"seed arm parent solves updates sha256"),
            extra=d["dimensions"]["additions"],**{k:v for k,v in p.items() if k!="components"}))
    for path in sorted(report.DATA.glob("v2*/chip_transfer.json")):
        q=read(path)
        assert not q["os_input"] and not q["usd"]
        stage=q["stage"]
        seed=q["seed"]
        assert stage not in bank[seed]
        bank[seed][stage]=q
        meta=dict(run=path.parent.name,**report.subset(q,"seed checkpoint stage device"))
        if q["numerical"]:
            probes.append(dict(**meta,**q["numerical"]))
        for width,stats in q["messages"].items():
            cases=[r for r in q["pages"] if r["width"]==int(width)]
            assert len(cases)==stats["n"]==128
            assert stats["motion"]==sum(r["motion"] for r in cases)
            trials.append(dict(**meta,width=width,**stats))
        assert len(q["rows"])==q["motion"]["n"]==256
        transfer.append(dict(**meta,**q["motion"],frame=q["frame"],seconds=round(q["seconds"],3)))
    for seed,tests in bank.items():
        if "rehearse_gallery" not in tests:
            continue
        ref=tests["rehearse_gallery"]
        for arm,q in tests.items():
            if q is ref:
                continue
            assert q["frame"]==ref["frame"]
            samples=list(zip(ref["rows"],q["rows"],strict=True))
            assert all(a["index"]==b["index"] and a["start"]==b["start"] for a,b in samples)
            reaches=[p for p in samples if "hit" in p[0]]
            quiet=[p for p in samples if "quiet" in p[0]]
            lost=sum(a["hit"] and not b["hit"] for a,b in reaches)
            still=sum(a["quiet"] and not b["quiet"] for a,b in quiet)
            stopped=sum(a["proposed_ticks"]>0 and b["proposed_ticks"]==0 for a,b in reaches)
            unwanted=sum(v["raw"] for v in q["messages"].values())
            misses=sum(v["n"]-v["read"] for v in q["messages"].values())
            extra=q["motion"]["extra"]
            paired.append(dict(seed=seed,stage=arm,reference=ref["checkpoint"],tested=q["checkpoint"],
                lost_hits=lost,lost_quiet=still,new_still=stopped,extra=extra,
                uninvited=unwanted,unreadable=misses,
                clean=not any((lost,still,stopped,extra,unwanted,misses))))
    for name,values in (("views",examples),("contacts",controls),("widths",trials),("motor",transfer),
                        ("paired",paired),("agreement",probes)):
        if values:
            report.output("chip_"+name+".csv",values)
