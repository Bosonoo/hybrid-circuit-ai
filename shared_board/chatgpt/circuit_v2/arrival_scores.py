"""Check two independent sensory diagnostics from the saved records only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def onset():
    sources=[]
    taps=[]
    for f in sorted(report.DATA.glob("v2arrival*/arrival.json")):
        cfg=read(f.parent/"settings.json")
        earlier=report.DATA/cfg["previous"]
        original=read(earlier/"settings.json")
        assert cfg["digest"]==original["digest"] and cfg["seed"]==original["seed"]
        assert cfg["arm"] in original["tests"] and not cfg["os_input"] and not cfg["usd"]
        key="tools_{}_{}.json".format(cfg["origin"],cfg["arm"])
        panel=read(earlier/key)
        r=read(f)
        rows=r["observations"]
        checks=r["matches"]
        actuals=[x for x in checks if "same" in x]
        valid=bool(checks and rows and all(x["valid"] for x in checks))
        assert r["valid"]==valid and all(x["valid"]==(x["delta"]<=.1 and x["same"]) for x in actuals)
        ident=dict(run=f.parent.name,**report.subset(cfg,"seed previous checkpoint origin arm steps device"))
        correct=over=miss=wrong=0
        for event in rows:
            item=panel["rows"][event["i"]]
            reference=item["stroke"]["strokes"][event["index"]]
            assert event["stable"]==reference["stable"] and event["expected"]==reference["start_error"]
            if not valid:
                continue
            assert event["tick"]==reference["down"]
            spikes={v["dt"]:v for v in event["values"]}
            entry=spikes[0]
            stable=event["stable"]
            alarm=entry["local"][0]>1.
            correct+=stable
            over+=alarm
            wrong+=alarm and stable
            miss+=not alarm and not stable
            for j,v in spikes.items():
                if stable and j!=0:
                    continue
                taps.append(dict(**ident,**report.subset(event,"i index tick stable expected"),
                         **report.subset(v,"dt phase intent incoming pulse old_speed drive before after"),
                         **{"lag_"+str(int(k)):a for k,a in zip(cfg["times"],v["local"],strict=True)}))
        sources.append(dict(**ident,valid=valid,traces=len(actuals),
              gap=max(x["delta"] for x in actuals),levels=sum(x["same"] for x in actuals),
              matches=sum(x["valid"] for x in checks),tests=len(checks),readings=len(rows),
              stable=correct if valid else "",alarm=over if valid else "",
              false_alarm=wrong if valid else "",missed=miss if valid else ""))
    return sources,taps


def optical():
    sources=[]
    cases=[]
    for f in sorted(report.DATA.glob("v2linecheck*/linecheck.json")):
        z=read(f)
        data=read(f.parent/"practice.json")
        base=read(report.DATA/Path(z["checkpoint"]).parent/"backoff.json")
        assert z["curves"]==data["curves"] and base["sha256"]==z["source"] and base["seed"]==z["seed"]
        assert z["n"]==4096 and z["steps"]==24 and not z["usd"] and not z["os_input"]
        for method,series in z["curves"].items():
            ident=dict(run=f.parent.name,method=method,**report.subset(z,"seed checkpoint origin probe"))
            held=[u for u in z["cases"].values() if u["method"]==method]
            assert len(held)==4*6 and len({(u["face"],u["case"]) for u in held})==24
            for u in held:
                kind=u["case"]
                assert u["n"]==(256 if kind=="random" else 1)
                true=u["accepted"] if kind=="real" else u["n"]-u["accepted"]
                assert true==u["hits"] and u["pass_line"]==(true>=.99*u["n"])
                primary=kind not in ("two","partial") and u["face"] in (2,3)
                assert primary==u["primary"]
                cases.append(dict(**ident,**{k:v for k,v in u.items() if k!="method"}))
            actual=all(u["pass_line"] for u in held if u["primary"])
            assert actual==z["status"][method]
            x,y=series["real"],series["corrupt"]
            assert x["n"]+y["n"]==z["n"]
            sources.append(dict(**ident,steps=z["steps"],l2=z["l2"],cases=z["n"],
                    train_yes=x["accepted"],train_no=y["n"]-y["accepted"],
                    cut=series["point"],bias=series["coefficient"][0],
                    slope=series["coefficient"][1],primary_pass=actual))
    return sources,cases


def emit():
    motion,signals=onset()
    shapes,held=optical()
    for name,data in (("arrival",motion),("arrival_signals",signals),("linecheck",shapes),
                      ("linecheck_faces",held)):
        if data:
            report.output(name+".csv",data)


if __name__=="__main__":
    emit()
