"""Private records to de-identified count tables for native memory interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    banks=[]
    panels=[]
    for sf in sorted(report.DATA.glob("v2tracewrite*/settings.json")):
        folder=sf.parent
        def read(name):
            return report.read((folder/name).relative_to(report.DATA).as_posix())
        s=read("settings.json")
        assert s["device"]=="cpu" and not (s["updates"] or s["os_input"] or s["usd"])
        assert s["privileged"]=="cut on picture only, direct characters"
        if not (folder/"meter.json").is_file():
            continue
        entry=dict(run=folder.name,**report.subset(s,"seed checkpoint digest prior"))
        value=read("meter.json")
        assert value["matched"] and value["gap"]==0 and len(value["banks"])==8
        banks.extend(dict(**entry,gap=value["gap"],**b) for b in value["banks"])
        for arm in s["conditions"]:
            if not (folder/(arm+".json")).is_file():
                continue
            d=read(arm+".json")
            assert d["arm"]==arm and len(d["rows"])==10
            for part in dict.fromkeys(r["part"] for r in d["rows"]):
                rows=[r for r in d["rows"] if r["part"]==part]
                assert len(rows)==5 and all(r["n"]==len(r["output"])==14 and r["arm"]==arm for r in rows)
                right={r["test"]:r["right"] for r in rows}
                assert set(right)=={"name","picture","cup","ball","ack"}
                if part=="familiar":
                    assert right==d["grades"]
                    assert d["thresholds"]==(min(right[k] for k in ("name","picture","ball"))>=13)
                panels.append(dict(**entry,arm=arm,part=part,n=14,**right,
                         joint=d["thresholds"] if part=="familiar" else "",cumulative_seconds=d["elapsed"]))
    if banks:
        report.output("trace_banks.csv",banks)
    if panels:
        report.output("trace_panels.csv",panels)
    return len(banks),len(panels)


if __name__=="__main__":
    print(*emit())
