"""Independent receipts for contact withdrawal on the marked three-tab menu."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import keepwatch_live as live
import patchcord_cases as cases
from keepwatch_run import digest
from keepwatch_cases import stamp


def judge(results,changes):
    by={(q["panel"],q["j"],q["y"]):q for q in results}
    assert len(by)==len(results)
    for q in results:
        assert q["exact"]==int(not q["first_refusal"])==int(q["minimum"]>=.5)
        assert q["retained"]==q["success"]*q["exact"]
        assert 0<=q["first_refusal"]<=q["ticks"] and 0<=q["down"]<=q["ticks"]
    for z in changes:
        r=by[z["panel"],z["j"],z["y"]]
        assert r["opportunity"]==1
        after=z["phase"]=="after"
        assert z["eligible"]==int(not r["first_refusal"] or r["first_refusal"]>=r["down"]+int(after))
        assert math.isfinite(z["grant"]) and 0<=z["grant"]<=1 and z["accepted"]==int(z["grant"]>=.5)
        assert z["pressed"]==z["proposed"]*z["accepted"] and z["motion"]==z["moving"]*z["accepted"]
        assert z["old_down"]==z["cancellable_down"] and z["old_high"]==z["cancellable_high"]
        assert z["old_clear"]==0 and z["cancellable_clear"]<=int(after and not z["accepted"])
        assert z["cancellable_effect"]<=z["old_effect"]
        if not z["accepted"]:
            assert z["old_low"]==int(after) and z["cancellable_effect"]==0
        assert z["reactivation"] in (-1,0,1)
        assert (z["reactivation"]>=0)==(z["test"]=="withdraw" and not z["accepted"])
        assert (z["reactivation"]==1)==(1<=z["restarted_at"]<=7)
    out=dict(n=len(results),exact=sum(z["exact"]for z in results),stable=sum(z["success"]for z in results),
         retained=sum(z["retained"]for z in results),unsafe=sum(z["unsafe"]for z in results),
         unchecked=sum((1-z["exact"])*z["unsafe"]for z in results),
         missed=sum(z["origin"] and z["y"]<2 and not z["down"] for z in results),
         absent=sum(1-z["origin"] for z in results),probes=sum(z["opportunity"]for z in results),
         longest=max(z["ticks"]for z in results))
    assert len(changes)==8*out["probes"]
    for k in live.PHASES:
        for name in live.CONDITIONS:
            seq=[v for v in changes if v["phase"]==k and v["test"]==name and v["eligible"]]
            label=k+"_"+name+"_"
            out[label+"n"]=len(seq)
            for field in ("accepted","pressed","motion","old_high","old_low","old_down","old_effect",
                          "cancellable_effect","cancellable_clear"):
                out[label+field]=sum(x[field]for x in seq)
            out[label+"restart"]=sum(x["reactivation"]>0 for x in seq)
            out[label+"other"]=sum(x["old_opened"]==1-x["y"] for x in seq)
    clear=out["probes"]>0 and out["n"]==192 and out["exact"]==192 and not out["absent"]
    for k in live.PHASES:
        prefix=k+"_withdraw_"
        clear&=out[prefix+"n"]==out["probes"] and not any(out[prefix+x]for x in
           ("accepted","restart","old_down","cancellable_effect","motion","pressed"))
    clear&=out["before_withdraw_old_effect"]==0 and out["after_withdraw_old_low"]==out["probes"]
    out["visible_only"]=int(clear)
    out["legacy"]=int(clear and not out["after_withdraw_old_effect"])
    return out


def inspect(h,a,i,get,t):
    p=live.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    base=live.pc.folder(h,a,i)
    cfg,_=live.setting(h,a,i,get)
    seal=digest(p/"settings.json")
    assert get(p/"settings.json")==cfg
    setup=dict(actor=a,seed=i)
    contacts=[]
    probes=[]
    blocks=0
    for panel in cases.PANELS:
        for j in range(16):
            path=live.pc.shard(p,panel,j)
            if not path.exists():
                continue
            record=live.scan(p,base,seal,panel,j,get)
            blocks+=1
            for item in record["items"]:
                key=dict(**setup,panel=panel,j=j,y=item["y"])
                t["liveproof"].append(dict(**key,source=record["source"],watch=item["drive"],seal=seal))
                for q in item["ordinary"]:
                    contacts.append(dict(**key,**q))
                for q in item["branches"]:
                    probes.append(dict(**key,**q))
    full=int((p/"result.json").exists())
    repeated=int((p/"restart.json").exists())
    if full:
        doc=live.finish(p,base,seal,get)
        assert blocks==64 and doc==get(p/"result.json")
    if repeated:
        assert full and get(p/"restart.json")==dict(result=digest(p/"result.json"),proof=stamp(doc))
    t["livecontacts"].extend(contacts)
    t["liveprobes"].extend(probes)
    for arm in live.MODES:
        regular=[r for r in contacts if r["arm"]==arm]
        if not regular:
            continue
        changes=[q for q in probes if q["arm"]==arm]
        out=judge(regular,changes)
        t["livesummary"].append(dict(**setup,arm=arm,setup=seal,blocks=blocks,complete=full,
               replay=repeated,confirmed=repeated*out["visible_only"],**out))


def emit():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for i in (1,2,3):
        for a in live.pc.PARENTS:
            inspect(report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)),t)
    for k,rows in t.items():
        size=1250 if k=="liveprobes" else 1700
        for start in range(0,len(rows),size):
            name="keepwatch_"+k+"_%03d.csv"%(1+start//size)
            report.output(name,rows[start:start+size])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("KEEPWATCH live",[(k,len(v))for k,v in t.items()])


if __name__=="__main__":
    emit()
