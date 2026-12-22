"""WORDWATCH. Release only scalar alarms, ablations and verified receipt hashes."""
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordwatch_run as r
import report
from wordwatch_run import m,signature,take,digest


def check(out,a,i):
    p=r.folder(a,i)
    if not (p/"settings.json").is_file():
        return
    s=r.spec(a,i)
    assert take(p/"settings.json")==s
    info=dict(actor=a,seed=i)
    out["inputs"].append(dict(**info,parent=s["parent"],open=s["checkpoint"],source=s["source"],
        body=s["body"],code=signature(s["code"]),design=signature([s['shift'],s['size']]),spec=signature(s)))
    if not (p/"result.json").is_file():
        return
    doc=take(p/"result.json")
    assert doc["settings"]==signature(s)
    out["inputs"][-1].update(contacts=doc["count"],active=doc["active"],pattern=doc["lexical"])
    repeat=int((p/"restart.json").is_file())
    if repeat:
        assert take(p/"restart.json")==r.repeat(p,doc)
    for name,fit in doc["calibration"].items():
        assert fit["proof"]==signature([fit["w"],fit["threshold"]])
        assert len(fit["w"])==fit["width"]
        out["fits"].append(dict(**info,arm=name,threshold=fit["threshold"],size=fit["width"],
                               receipt=fit["proof"]))
    for group,names in (("practice",m.TRAIN),("held",m.HELD)):
        data=doc[group]
        assert data["threshold"]==m.qualify(data["summary"])
        assert set(m.ARMS)==set(data["summary"])==set(doc["calibration"])
        assert len(data["trials"])==48*len(m.ARMS)
        assert set(m.ARMS)=={row["arm"] for row in data["trials"]}
        identity=None
        for arm in m.ARMS:
            w=doc["calibration"][arm]
            trial=[u for u in data["trials"] if u["arm"]==arm]
            ids=[(u["panel"],u["draw"],u["j"],u["signals"],u["book"]) for u in trial]
            if identity is None:
                identity=ids
            assert ids==identity and {k[0] for k in ids}==set(names)
            assert len(ids)==len(set(ids))==48 and m.total(trial)==data["summary"][arm]
            t=w["threshold"]
            for u in trial:
                assert u["unscheduled"]==int(u["v_clean"]>t)
                assert u["prior"]==int(u["valid"] and 0<u["first"]<u["point"])
                assert u["noticed"]==int(u["valid"] and u["v_push"]>t)
                assert u["timed"]==u["noticed"]*(1-u["prior"])
                assert u["suppressed"]==u["noticed"]*(1-int(u["v_swapped"]>t))
                assert u["decoy"]==int(u["valid"] and u["v_bystander"]>t)
                assert u["masked"]+u["timed"]==u["noticed"]
                assert (u["point"]>m.CUT)==bool(u["valid"])
                if arm=="blind":
                    assert u["suppressed"]==0
                out["trials"].append(dict(**info,series=group,**u))
            if group=="held":
                for category in ("was_target","was_seen","familiar_any_case"):
                    for status in (0,1):
                        sub=[u for u in trial if u["valid"] and u[category]==status]
                        out["overlap"].append(dict(**info,series=group,arm=arm,group=category,
                              familiar=status,**m.total(sub),rows=signature(sub),restored=repeat))
            for panel in (*names,"all"):
                block=[u for u in trial if u["panel"]==panel or panel=="all"]
                out["summary"].append(dict(**info,series=group,panel=panel,arm=arm,
                        **m.total(block),rows=signature(block),restored=repeat))
        out["verdict"].append(dict(**info,series=group,qualified=int(group=="held" and
                         data["threshold"] and repeat),met=data["threshold"],restored=repeat,
                         receipt=digest(p/"result.json"),evidence=signature(data)))


def emit():
    tables=defaultdict(list)
    for i in (1,2,3):
        for a in r.PARENTS:
            check(tables,a,i)
    for k,b in tables.items():
        step=780
        for j in range(0,len(b),step):
            name="wordwatch_"+k+"_%02d.csv"%(1+j//step)
            report.output(name,b[j:j+step])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("WORDWATCH",len(tables["inputs"]),len(tables["verdict"]),len(tables["trials"]))


if __name__=="__main__":
    emit()
