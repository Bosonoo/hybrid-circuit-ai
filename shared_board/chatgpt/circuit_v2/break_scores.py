"""The examiner looks at the recovery drives only after recording the visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def emit():
    locations=[]
    samples=[]
    identity=[]
    for f in sorted(report.DATA.glob("v2break*/settings.json")):
        root=f.parent.relative_to(report.DATA)
        m=report.read(root/f.name)
        if "weights" not in m or "previous" not in m:
            continue
        assert m["device"]=="cpu" and not m["os_input"] and not m["usd"] and not m["updates"]
        base=dict(run=root.name,**report.subset(m,"seed checkpoint previous style mode split"))
        for origin in m["origins"]:
            file=root/f"inspection_{origin}.json"
            if not (report.DATA/file).is_file():
                continue
            study=report.read(file)
            joins=report.read(Path(m["previous"])/f"join_{origin}.json")
            assert joins["sha256"]==study["snapshot"]
            n=study["n"]
            assert n==len(study["rows"]) and len(joins["rows"])==4*n
            rows=study["rows"]
            for i,r in enumerate(rows):
                low=r["factor"]<.65
                assert low==r["suppressed"]
                assert r["yes"]==joins["rows"][i]["first"] and r["no"]==joins["rows"][i+n]["first"]
                assert r["no_entry"]==all(not joins["rows"][i+j]["ink"]["down"] for j in (0,n))
                locations.append(dict(**base,origin=origin,**r))
            matched=sum(r["decided"] and r["suppressed"]==r["no_entry"] for r in rows)
            assert study["matched"]==matched
            samples.append(dict(**base,origin=origin,n=n,eligible=sum(t["decided"] for t in rows),matched=matched,
                          suppressed=sum(t["suppressed"] for t in rows),no_entry=sum(t["no_entry"] for t in rows),
                          ceiling=min(t["alternate"] for t in rows),snapshot=study["snapshot"]))
    for f in sorted(report.DATA.glob("v2match*/settings.json")):
        root=f.parent.relative_to(report.DATA)
        m=report.read(root/f.name)
        if m.get("stage") not in ("seam","hinge","dock","land","mail","visor"):
            continue
        base=dict(run=root.name,**report.subset(m,"seed stage control candidate mode split"))
        for origin in m["origins"]:
            file=root/f"match_{origin}.json"
            if not (report.DATA/file).is_file():
                continue
            record=report.read(file)
            gap=max(record[k] for k in ("sim","world","cut_body","initial","stopped","original","paint",
                 "events","links","slow","streams","ten"))
            assert record["passed"]==(record["discrete"] and record["display"] and gap<=1.e-6)
            identity.append(dict(**base,**record,maximum=gap))
    for name,rows in (("cases",locations),("summary",samples),("comparison",identity)):
        if rows:
            report.output("break_"+name+".csv",rows)


if __name__=="__main__":
    emit()
