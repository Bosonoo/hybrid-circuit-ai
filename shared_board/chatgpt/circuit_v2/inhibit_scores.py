"""Reproduce optical and concurrent-movement checks from saved records."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from ordered_scores import read


def panel(paths):
    rows=[]
    for a,b in paths:
        for x,y in zip(a["rows"],b["rows"],strict=True):
            assert x["id"]==y["id"] and x["layout"]==y["layout"]
            for k in ("arm","condition","text","valid","query","input","cut"):
                assert x.get(k)==y.get(k),k
            rows.append((x,y))
    a=[(x,y) for x,y in rows if x.get("legal",x.get("valid",x.get("arm") in ("original","change")))]
    b=[(x,y) for x,y in rows if (not x.get("legal",x.get("valid",x.get("arm") in ("original","change"))))]
    m=dict(n=len(rows),approved=len(a),protected=len(b))
    for name,batch in (("approved",a),("negative",b)):
        m.update({name+"_"+k:v for k,v in dict(
           old=sum(x["complete"] for x,_ in batch),new=sum(y["complete"] for _,y in batch),
           lost=sum(x["complete"] and not y["complete"] for x,y in batch),
           recovered=sum(not x["complete"] and y["complete"] for x,y in batch),
           risk_before=sum(x["unsafe"] for x,y in batch),risk_after=sum(y["unsafe"] for x,y in batch),
           new_risk=sum(not x["unsafe"] and y["unsafe"] for x,y in batch)).items()})
    return m


def emit():
    data=defaultdict(list)
    for p in sorted(report.DATA.glob("v2*/impending.json")):
        z=read(p)
        assert z["diagnostic"] and not z["usd"] and not z["os_input"]
        for a in z["items"]:
            assert a["summary"]["n"]==len(a["records"])
            data["onsets"].append(dict(audit=p.parent.name,**report.subset(a,"run task split seed"),**a["summary"]))
            for row in a["records"]:
                if not row["stable"] or row["contact1"] or row["contact2"]:
                    data["signals"].append(dict(audit=p.parent.name,run=a["run"],**row))
    for k in ("unique","lead","union"):
        for p in sorted(report.DATA.glob("v2*/"+k+".json")):
            z=read(p)
            assert z["verified"] and not z["os_input"] and not z["usd"] and z["updates"]==0
            assert z["neutral"]==0.
            meta=dict(run=p.parent.name,seed=z["seed"],checkpoint=z["checkpoint"],
                     digest=z["sha256"],source=z["source"],solves=z["solves"],neutral=z["neutral"],
                     additions=z["dimensions"]["additions"],live=sum(z["dimensions"]["state"].values()))
            data["fits"].append(dict(**meta,coeff=z["coeff"],eligible_probe=z.get("eligible")))
            for trial in z.get("tests",[]):
                for arms in ("full","no_spread"):
                    r=trial[arms]
                    assert r["n"]==4096 and r["right"]==r["single"]+2048-r["blank"]-r["double"]
                    data["optic"].append(dict(run=p.parent.name,seed=z["seed"],split=trial["split"],
                                       projection=arms,**r))
    banks=defaultdict(dict)
    for p in sorted(report.DATA.glob("v2reply*/permission_[0-9]*_[0-9].json")):
        cfg=read(p.parent/"settings.json")
        z=read(p)
        i=(cfg["seed"],cfg["split"],cfg["device"],z["origin"],z["block"])
        name=cfg["stage"].removeprefix("rehearse_")
        assert name not in banks[i]
        banks[i][name]=(p.parent.name,z)
    totals=defaultdict(list)
    for (seed,split,device,o,b),records in banks.items():
        for name,(run,z) in records.items():
            if "recent_speed" not in records or name=="recent_speed":
                continue
            old,q=records["recent_speed"]
            for key in ("conditions","questions","frames","timing","entry_light"):
                assert z[key]==q[key],(run,old,key)
            marks=panel([(q,z)])
            meta=dict(seed=seed,split=split,device=device,origin=o,block=b,old=old,run=run)
            data["authority"].append(dict(**meta,**marks))
            totals[seed,split,device,name].append((q,z))
    for (seed,split,device,name),items in totals.items():
        m=panel(items)
        done=split=="dev" and len(items)==16
        safe=(not m["approved_lost"] and not m["negative_lost"] and
              m["negative_new"]==m["protected"] and not m["approved_risk_after"]
              and not m["negative_risk_after"] and m["approved_new"]>=.9*m["approved"])
        data["preserved"].append(dict(seed=seed,split=split,device=device,stage=name,
                 banks=len(items),eligible=done,preserves=done and safe,**m))
    for verb,pre in (("return","pause"),("join","cut"),("two",None)):
        by=defaultdict(dict)
        for p in sorted(report.DATA.glob("v2*/"+verb+"_[0-9]*.json")):
            cfg=read(p.parent/"settings.json")
            name=cfg["stage"].removeprefix("rehearse_")
            if name not in ("recent_speed","lead","rejoin","unique") or "mode" in cfg:
                continue
            if pre is None and cfg.get("arm")!="base":
                continue
            z=read(p)
            src=(read(report.DATA/cfg["previous"]/f"{pre}_{z['origin']}.json") if pre else z)
            group=(cfg["seed"],cfg.get("split","base"),cfg["device"],z["origin"])
            assert name not in by[group]
            by[group][name]=(src,z)
        for (seed,split,device,origin),cases in by.items():
            for candidate,parent in (("lead","rejoin"),("unique","recent_speed"),("lead","recent_speed")):
                if candidate not in cases or parent not in cases:
                    continue
                left,a=cases[parent]
                right,b=cases[candidate]
                for k in (("requests","prompt","choices","board") if pre else ("frames","query")):
                    assert left[k]==right[k]
                initial=left["ink"]==right["ink"] if pre else None
                data["physical"].append(dict(verb=verb,seed=seed,device=device,split=split,origin=origin,
                     parent=parent,candidate=candidate,same_prefix_ink=initial,**panel([(a,b)])))
    for key,rows in data.items():
        if rows:
            report.output("inhibit_"+key+".csv",rows)


if __name__=="__main__":
    emit()
