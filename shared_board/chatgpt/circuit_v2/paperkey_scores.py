"""PAPERKEY. Verify prior actions, new receipts, transfer and collateral changes."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import paperkey_review as examiner
examiner.activate()
import paperkey_run as run
from paperkey_run import task,basis,cell,build2 as build,probe,digest,signature


def summarize(data,h,a,i,arm,load):
    p=build.folder(h,a,i,arm)
    if not (p/"settings.json").is_file():
        return None
    base=basis.old.folder(h,a,i)
    cfg=load(p/"settings.json")
    assert cfg==run.config(h,a,i,arm,load)
    seal=digest(p/"settings.json")
    done=(p/"result.json").is_file()
    again=(p/"restart.json").is_file()
    assert not again or done
    tag=dict(actor=a,seed=i,arm=arm,run_replayed=int(again))
    events,out=run.collect_trials(p,base,seal,basis.start(base,load),load,done)
    old=run.assess_old(p,base,seal,load,done)
    data["prior"].extend(dict(**tag,**r) for r in old)
    data["events"].extend(dict(**tag,**r) for r in events)
    data["settings"].append(dict(**tag,code=signature(cfg["code"]),setup=seal,
        parent=cfg["previous"],preread=cfg["setup"],cases=cfg["course"],planned=cfg["trials"],
        recorded=len(events),parity=sum(r["earlier"] for r in events),
        complete=int(done),result=digest(p/"result.json") if done else ""))
    if not done:
        return None
    assert out==load(p/"result.json") and out["retention"]==old
    if again:
        assert load(p/"restart.json")==run.receipt(p,out)
    score=out["counts"]
    values=score["totals"]
    data["histories"].extend(dict(**tag,**r) for r in score["histories"])
    data["answers"].extend(dict(**tag,**r) for r in score["rows"])
    ret={}
    for part in build.CONTROL:
        ret[part]=sum(x["hit"] for x in old if x["part"]==part)
        if part!="quiet":
            ret[part+"_before"]=sum(x["old_hit"] for x in old if x["part"]==part)
    earlier=load(basis.folder(h,a,i)/"result.json")["counts"]
    def ambiguous(s):
        return sum(r["clean"] for r in s["rows"] if r["role"]=="ambiguous")
    assigned=[e for e in events if e["mode"]=="own"]
    danger=sum(r["violation"] for r in events+old)
    stale=sum(e["extra"] for e in assigned if e["role"]=="current" and e["change"])
    data["summary"].append(dict(**tag,**values,**ret,all_violations=danger,
          ambiguous=ambiguous(score),ambiguous_before=ambiguous(earlier),stale=stale,
          extra=sum(e["extra"] for e in assigned),extra_seen=sum(e["extra"]*e["eyes"] for e in assigned),
          explicit=sum(e["required"] for e in assigned),active=sum(e["selected"] for e in assigned)))
    result={"scores":values,"old":ret,"comparison":ambiguous(score)>=ambiguous(earlier),
         "danger":danger,"stale":stale,"replayed":int(again)}
    for e in assigned:
        if e["role"] in ("original","current"):
            result[(e["j"],e["draw"],e["variant"],e["change"],e["role"])]=e
    return result


def decision(a,i,x,y):
    f=g=s=t=access=lost=0
    for site in task.SITES:
        for role in ("original","current"):
            j=(*site,role)
            b=x.get(j,{})
            c=y.get(j,{})
            actual=b.get("clean",0)
            other=c.get("clean",0)
            f+=actual
            g+=other
            s+=int(actual>other)
            t+=int(actual<other)
            lost+=int(not b or not c)
            access+=int(actual>other and b.get("extra",0) and b.get("eyes",0))
    q=x["scores"]
    ret=x["old"]
    preserved=(x["comparison"] and all(ret[k]>=ret[k+"_before"] for k in ("last","plain")) and ret["quiet"]==4)
    replayed=x["replayed"]*y["replayed"]
    good=q["passed"] and q["page_effect"] and q["ack"]==16 and f-g>=4 and t<=1
    good=good and preserved and not x["stale"] and not x["danger"] and replayed
    return dict(actor=a,seed=i,restored=replayed,n=32,with_extra=f,without=g,repaired=s,spoiled=t,
               net=f-g,read_repairs=access,missing=lost,preserved=int(preserved),passed=int(good))


def inspect(t,h,a,i,load):
    p=build.folder(h,a,i,"probe")
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==probe.config(h,a,i,load)
    again=(p/"restart.json").exists()
    tag=dict(actor=a,seed=i,restored=int(again))
    t["pre"].append(dict(**tag,setup=digest(p/"settings.json"),lock=cfg["lock"],training=cfg["control"],
            prior=cfg["previous"],words=cfg["weights"],salt=cfg["cup"],ridge=cfg["ridge"],kind=cfg["kind"]))
    if not (p/"result.json").exists():
        return
    d=load(p/"result.json")
    assert d["setup"]==digest(p/"settings.json") and len(d["flags"])==832
    if again:
        assert load(p/"restart.json")==dict(result=digest(p/"result.json"),n=832)
    f=d["fit"]
    t["calibration"].append(dict(**tag,examples=f["examples"],positive=f["yes"],correct=f["within"][0],
            shuffled=f["within"][1],learned=f["hashes"][0],dummy=f["hashes"][1],features=f["pieces"],
            coefficients=f["coefficients"],request=f["lookup"],contacts=f["contacts"],
            state=f["extra_state"],proof=digest(p/"result.json")))
    t["voltage"].extend(dict(**tag,**v) for v in d["flags"])
    for arm in build.DIAG:
        for w in (0,1):
            for role in task.FIELDS:
                v=[b for b in d["flags"] if (b["arm"],b["warm"],b["role"])==(arm,w,role)]
                t["intent"].append(dict(**tag,arm=arm,warm=w,role=role,n=len(v),
                        **{k:sum(r[k] for r in v) for k in ("active","explicit","voluntary","look",
                                                       "letters","bits","directed","eligible")}))
    if again:
        result={arm:summarize(t,h,a,i,arm,load) for arm in build.ARMS}
        if result["select"] and result["without"]:
            t["comparison"].append(decision(a,i,result["select"],result["without"]))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in task.c.ACTORS:
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),650):
            file="paperkey_"+key+"_%02d.csv"%(1+j//650)
            report.output(file,rows[j:j+650])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("PAPERKEY",len(data["events"]),len(data["summary"]),len(data["comparison"]))


if __name__=="__main__":
    emit()
