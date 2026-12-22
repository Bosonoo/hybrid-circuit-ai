"""Publish matched simulator action counts, fingerprints, resumption checks, no pixels."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import releasepoint as task


def audit(h,i,get,tables):
    p=h/("v2releasepoint"+str(i))
    if not (p/"result.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert task.protocol(i)==cfg
    z=get(p/"result.json")
    assert z["setup"]==task.proof(cfg)
    samples=task.read(p/"snapshots.private")
    assert task.proof(samples)==z["snapshot"]
    assert samples["rows"]==z["rows"] and z["groups"]==task.judge(i,z["rows"])
    assert len(samples["records"])==len(z["rows"])
    replay=int((p/"restart.json").exists())
    meta=dict(n=0,latched=0,pending=0,held=0)
    for x,s in zip(z["rows"],samples["records"],strict=True):
        assert x["saved"]==task.proof(s)
        assert x["ending"]==s["tail"]["final"] and x["action"]==s["tail"]["tape"]
        assert (s["kind"],s["live"],s["j"])==(x["panel"],x["guard"],x["j"])
        pending=int(bool(s["tail"]["after"]["world"]["pending"]))
        active=int(bool(s["extra"]))
        assert active==int(x["guard"] and x["panel"]=="reverse")
        meta["held"]+=int(s["held"]["world"]["down"])
        meta["latched"]+=active
        meta["pending"]+=pending
        meta["n"]+=1
        tables["events"].append(dict(**x,completed=replay,deferred=pending,rearm=active,
              touches=int(x["typed"]>0 or x["submit"]>0 or
                  (x["panel"] in ("move","menu","roundtrip","swap") and x["opened"]>=0))))
    if replay:
        r=get(p/"restart.json")
        assert r==dict(blocks=meta["n"],held=meta["held"],echo=2*task.N,
                       latched=meta["latched"],content=task.proof(z["rows"]))
    tables["settings"].append(dict(seed=i,config=z["setup"],data=z["snapshot"],replay=replay,
        code=task.proof(cfg["code"]),software=cfg["python"],numpy=cfg["numpy"],rng=cfg["base"]+i,
        layouts=cfg["n"],**meta))
    for g in z["groups"]:
        group=[t for t in tables["events"] if t["seed"]==i and t["panel"]==g["panel"]]
        tables["summary"].append(dict(seed=i,panel=g["panel"],hazard=g["hazard"],paired=g["n"],
               legacy_commits=sum(t["touches"] for t in group if not t["guard"]),
               protected_commits=sum(t["touches"] for t in group if t["guard"]),
               old_submit=g["old_submit"],submit=g["sent"],old_chat=g["old_chat"],
               veto=g["interventions"],released=g["released"],protected_down=g["held"],replay=replay))


def emit():
    assert not sys.flags.optimize
    h=report.DATA
    tables=defaultdict(list)
    for i in (1,2,3):
        audit(h,i,lambda p:report.read(p.relative_to(h)),tables)
    for k,rows in tables.items():
        for j in range(0,len(rows),700):
            name="releasepoint_"+k+"_%02d.csv"%(1+j//700)
            report.output(name,rows[j:j+700])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("RELEASEPOINT",len(tables["events"]),len(tables["summary"]))


if __name__=="__main__":
    emit()
