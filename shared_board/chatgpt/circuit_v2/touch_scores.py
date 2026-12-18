"""Check the physical contact trace against its archived movement tape."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report as r


def emit():
    checks=[]
    samples=[]
    touch=[]
    mail=[]
    for p in sorted(r.DATA.glob("v2touch*/observations.json")):
        d=r.read(p.relative_to(r.DATA))
        z=r.read(Path(p.parent.name)/"settings.json")
        key=dict(run=p.parent.name,study=d["study"],origin=d["origin"],previous=d["previous"],
                 checkpoint=z["checkpoint"],seed=z["seed"])
        assert d["proof"]["valid"] and d["hidden"]==0 and d["replay"]<=1.e-6
        assert not z["os_input"] and not z["usd"] and not z["updates"]
        for test in d["proof"]["cases"]:
            assert test["matched"] and test["action"] and test["surface"]
            checks.append(dict(**key,**test,hidden=d["hidden"],replay=d["replay"]))
        samples.extend(dict(**key,**x) for x in d["rows"])
        if d["study"]=="land":
            for x in d["rows"]:
                if x["down"]!=x["tick"] or x["stroke"]<=0:
                    continue
                assert abs(math.hypot(x["x"]-x["dx"]-x["ideal"][0],
                        x["y"]-x["dy"]-x["ideal"][1])-x["actual_before"])<1.e-4
                touch.append(dict(**key,**r.subset(x,"index stroke tick ideal actual_before real speed left reference_error normal_error displacement_error bias")))
        else:
            for j in sorted({x["index"] for x in d["rows"]}):
                rows=[x for x in d["rows"] if x["index"]==j]
                mail.append(dict(**key,index=j,n=len(rows),actual=max(x["left"] for x in rows),
                                 alternative=max(x["test_left"] for x in rows)))
    for name,rows in (("touch_check",checks),("touch_trace",samples),("touch_before",touch),("touch_strip",mail)):
        if rows:
            r.output(name+".csv",rows)
    audits=[]
    for p in sorted(r.DATA.glob("v2scaleaudit*/v2mural*.json")):
        a=r.read(p.relative_to(r.DATA))
        assert p.stem==a["previous"] and len(a["rows"])==8
        ref=r.read(Path(p.stem)/f'cut_{a["origin"]}.json')
        assert ref["sha256"]==a["cut"]
        assert max(x["original_gap"] for x in a["rows"])==a["max_error"]
        for x in a["rows"]:
            assert abs(math.hypot(x["ex"],x["ey"])-x["distance"])<.00001
            k=1.-16/x["size"]
            assert abs(math.hypot(x["ex"]-k*x["dx"],x["ey"]-k*x["dy"])-x["original_gap"])<.00001
            audits.append(dict(run=p.parent.name,**r.subset(a,"previous origin checkpoint sha256 cut"),**x))
    if audits:
        r.output("scale_boundary.csv",audits)
    matched=[]
    for p in sorted(r.DATA.glob("v2scalepair*/prefix_*.json")):
        a=r.read(p.relative_to(r.DATA))
        meta=r.read(Path(p.parent.name)/"settings.json")
        assert a["passed"]==bool(a["same"] and not any(a["prefix"].values()) and a["actions"])
        assert len(a["motion"])==len(a["sizes"])==a["n"]
        ref={x["index"]:x for x in audits if x["previous"]==meta["controls"] and x["origin"]==a["origin"]}
        for k,((dx,dy),norm) in enumerate(zip(a["motion"],a["sizes"],strict=True)):
            assert abs(math.hypot(dx,dy)-norm)<1.e-4
            remaining=math.hypot(dx-ref[k]["ex"],dy-ref[k]["ey"]) if ref else None
            matched.append(dict(run=p.parent.name,**r.subset(meta,"stage seed controls candidate"),
                     **r.subset(a,"origin n same actions passed other"),peak=max(a["prefix"].values()),
                     index=k,dx=dx,dy=dy,distance=norm,remaining=remaining))
    if matched:
        r.output("scale_pairs.csv",matched)


if __name__=="__main__":
    emit()
