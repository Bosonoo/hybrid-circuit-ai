"""BOOKENDR. Check against actual earlier BOOKEND motor records and private ink."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bookendr_run as r
from bookendr_run import (PARENTS,base,task,diagnosis,signature,digest,read,replay_existing)


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i):
    p=r.folder(h,a,i)
    q=base.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    prior=get(q/"settings.json")
    assert cfg==r.spec(h,a,i,get)
    tag=dict(actor=a,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
        file=digest(p/"settings.json"),parts=signature(cfg["code"])))
    t["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    records=[]
    measures=[]
    pilot=[]
    subset=[]
    for v in task.PANEL:
        src=base.source.ending.original(h,a,i,"open")/(v+".json")
        assert get(src)["proof"]==digest(src.with_suffix(".private"))
        stories=read(src.with_suffix(".private"))
        for d in task.ROWS:
            z=diagnosis.folder(h,a,i)/(v+str(d)+".json")
            assert get(z)["proof"]==digest(z.with_suffix(".private"))
            prediction=read(z.with_suffix(".private"))
            for j in task.COHORT:
                path=p/(base.token(v,d,j)+".json")
                if not path.exists():
                    continue
                new=get(path)
                old,previous,first=r.read_prior(q,v,d,j,prior,get)
                assert new==replay_existing(path,cfg)
                assert new["previous"]==digest(old) and new["memory"]==previous["memory"]
                assert new["route"]==signature(task.page(v,j,d))
                assert (v,d,j)==(new["panel"],new["draw"],new["j"])
                final=read(path.with_suffix(".private"))
                assert base.evidence(v,d,j,stories,final)==(new["controls"],new["result"])
                sample=dict(**tag,panel=v,draw=d,j=j)
                with np.load(path.with_suffix(".npz"),allow_pickle=False) as motion, \
                     np.load(old.with_suffix(".npz"),allow_pickle=False) as original:
                    for k in task.MODES:
                        obj=new["controls"][k]
                        here=final[k]["receipt"]
                        before=first[k]["receipt"]
                        ran=int(j in task.PILOT or k=="own" or (k=="other" and bool(before["page_calls"])))
                        assert ran==int(k in new["ran"])
                        n=before["appeared"] if before["appeared"]>=0 else before["ticks"]
                        assert all(before[u]==here[u] for u in ("first","visible","appeared"))
                        assert np.array_equal(motion[k][:n],original[k][:n])
                        if not ran or not before["page_calls"] or k=="blank":
                            assert np.array_equal(motion[k],original[k]) and first[k]==final[k]
                        t["branches"].append(dict(**sample,mode=k,fresh=ran,prefix=n,**obj["grade"],
                          output=obj["output"],steps=obj["steps"],trace=obj["movement"],
                          first=here["first"],applied=here["applied"],presses=here["presses"],
                          raw=here["total_raw"],misses=here["misses"],dropped=here["dropped"],
                          state=obj["state"],same=int(first[k]["text"]==final[k]["text"])))
                stats=r.compare(new,previous,final,first,prediction,j)
                t["visits"].append(dict(**sample,**new["result"],
                   **{"change_"+k:v for k,v in stats.items()},
                   before_record=digest(old),new_record=digest(path),state=new["memory"],
                   setup=new["config"],motion=new["movement"],answer=new["text"]))
                records.append(new)
                measures.append(stats)
                if j in task.PILOT:
                    assert new["saved"]==digest(path.with_suffix(".pt"))
                    pilot.append(new)
                    subset.append(stats)
    for name,rows,x in (("pilot",pilot,subset),("result",records,measures)):
        src=p/(name+".json")
        if not src.is_file():
            continue
        doc=get(src)
        assert doc==r.finish(cfg,rows,x)
        assert len(rows)==(4 if name=="pilot" else 48)
        restarted=int((p/"restart.json").exists())
        if restarted:
            assert base.proof(p,cfg,pilot)==get(p/"restart.json")
        hit=doc["totals"]
        delta=doc["comparison"]
        ok=int(bool(doc["eligible"] and restarted))
        t["summary"].append(dict(**tag,stage=name,**hit,
           **{"change_"+k:v for k,v in delta.items()},restarted=restarted,
           original_gate=ok,gain_gate=int(bool(ok and delta["net"]>=2 and hit["hurt"]<=
           get(q/(name+".json"))["totals"]["hurt"])),source=digest(src)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(t,report.DATA,a,i)
    for key,rows in t.items():
        for j in range(0,len(rows),920):
            name="bookendr_"+key+"_%02d.csv"%(j//920+1)
            report.output(name,rows[j:j+920])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("BOOKENDR",len(t["settings"]),len(t["visits"]),len(t["summary"]))


if __name__=="__main__":
    emit()
