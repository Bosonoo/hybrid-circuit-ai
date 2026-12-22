"""INKLING. Validate non-public observations and emit numerical summaries only."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkling_replay as r
import report
from inkling_run import (PARENTS,probe,c,base,desk,task,signature,read,digest,replay_existing)


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i):
    p=r.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert get(p/"reports.json")==r.version()
    t["code"].append(dict(actor=a,seed=i,module="inkling_replay",sha256=r.version()["sha256"]))
    assert cfg==r.settings(h,a,i,get)
    tag=dict(actor=a,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
                  record=digest(p/"settings.json"),sources=signature(cfg["code"])))
    t["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    if not (p/"fit.json").exists():
        return
    body=get(p/"fit.json")
    assert body==r.fitting(h,a,i,cfg,get)
    w=body["weights"]
    t["fit"].extend(dict(**tag,mode=k,n=body["names"],slope=v[0],bias=v[1],
         source=body["practice"],result=digest(p/"fit.json")) for k,v in w.items())
    if not (p/"short.json").is_file():
        return
    short,rows=r.short(h,a,i,w,get)
    assert short==get(p/"short.json")
    t["short"].extend(dict(**tag,**k,source=short["proof"]) for k in short["totals"])
    t["short_trials"].extend(dict(**tag,**k) for k in rows)
    prior=desk.folder(h,a,i)
    old=get(prior/"settings.json")
    records=[]
    details=[]
    pilot=[]
    pilots=[]
    for v in task.PANEL:
        src=base.source.ending.original(h,a,i,"open")/(v+".json")
        assert get(src)["proof"]==digest(src.with_suffix(".private"))
        stories=read(src.with_suffix(".private"))
        for d in task.ROWS:
            refs=r.reference(h,a,i,v,d,get)
            for j in task.COHORT:
                name=base.token(v,d,j)+".json"
                path=p/name
                if not path.is_file():
                    continue
                z=get(path)
                b=get(prior/name)
                assert z==replay_existing(path,cfg) and b==replay_existing(prior/name,old)
                assert z["observation"]==signature(refs[j]) and z["previous"]==digest(prior/name)
                assert (v,d,j)==(z["panel"],z["draw"],z["j"])
                assert z["memory"]==b["memory"] and z["route"]==signature(task.page(v,j,d))
                raw=read(path.with_suffix(".private"))
                was=read((prior/name).with_suffix(".private"))
                assert raw["deny"]==was["deny"]
                assert base.evidence(v,d,j,stories,raw)==(z["controls"],z["result"])
                act=raw["own"]["receipt"]
                data=r.measure(z,refs[j],w)
                info=dict(**tag,panel=v,j=j,draw=d)
                assert abs(act["levels"][3]-z["drive"])<=probe.TOL
                assert act["levels"][10]==z["planned"]
                assert z["steps"]==refs[j]["steps"]
                with np.load(path.with_suffix(".npz"),allow_pickle=False) as archive, \
                        np.load((prior/name).with_suffix(".npz"),allow_pickle=False) as before:
                    assert np.array_equal(archive["deny"],before["deny"])
                    for k in task.MODES:
                        part=raw[k]["receipt"]
                        if k!="deny":
                            n=act["appeared"] if act["appeared"]>=0 else act["ticks"]
                            assert np.array_equal(archive[k][:n],archive["own"][:n])
                        ran=int(j in task.PILOT or k=="own" or (k!="deny" and act["first"]==3))
                        assert ran==int(k in z["ran"])
                        t["branches"].append(dict(**info,mode=k,fresh=ran,**z["controls"][k]["grade"],
                            ticks=part["ticks"],raw=part["total_raw"],attempts=part["presses"],
                            applied=part["applied"],lost=part["dropped"],misses=part["misses"],
                            down=part["down"],wrong=part["wrong"],double=part["double"],tape=part["moved"],
                            sent=part["output"],state=part["review"]))
                t["visits"].append(dict(**info,**z["result"],planned=z["planned"],steps=z["steps"],
                    drive=z["drive"],reads=act["page_calls"],ticks=act["ticks"],
                    source=z["previous"],receipt=digest(path),memory=z["memory"],proposal=z["observation"]))
                t["estimates"].append(dict(**info,**data))
                records.append(z)
                details.append(data)
                if j in task.PILOT:
                    assert z["saved"]==digest(path.with_suffix(".pt"))
                    pilot.append(z)
                    pilots.append(data)
    for mark,rec,stats in (("pilot",pilot,pilots),("result",records,details)):
        f=p/(mark+".json")
        if f.is_file():
            assert len(rec)==(4 if mark=="pilot" else 48)
            actual=get(f)
            assert actual==r.finish(cfg,rec,stats,short)
            done=int((p/"restart.json").is_file())
            if done:
                assert get(p/"restart.json")==base.proof(p,cfg,pilot)
            t["alternate"].extend(dict(**tag,series=mark,**z) for z in actual["alternate"])
            t["summary"].append(dict(**tag,series=mark,**actual["totals"],
               **actual["evaluation"],receipt=digest(f),restored=done,original_gate=actual["eligible"],
               qualified=int(done and mark=="result" and actual["evaluation"]["passed"])))


def emit():
    tables=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(tables,report.DATA,a,i)
    for key,rows in tables.items():
        step=950 if key=="branches" else 2400
        for j in range(0,len(rows),step):
            f="inkling_"+key+"_%02d.csv"%(j//step+1)
            report.output(f,rows[j:j+step])
            assert (report.HERE/"metrics"/f).stat().st_size<940000
    print("INKLING",len(tables["settings"]),len(tables["short_trials"]),len(tables["visits"]))


if __name__=="__main__":
    emit()
