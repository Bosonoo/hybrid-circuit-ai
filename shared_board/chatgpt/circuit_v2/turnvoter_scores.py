"""TURNVOTER. Independent per-sign recount. No serialization of practice material or fitted weights."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import turnvoter_run as r
from turnvoter_run import old,signature,digest


def read(path):
    return report.read(path.relative_to(report.DATA))


def emit():
    h=report.DATA
    stats={}
    t=defaultdict(list)
    ids=r.p.tape()
    seen=r.learned(ids)
    names=r.cases.hold()
    ridge=read(old.folder(h,"original",0)/"result.json")["counts"]
    for i in (1,2,3):
        for k in r.cell.MODES:
            q=r.folder(h,k,i)
            if not (q/"settings.json").exists():
                continue
            setup=read(q/"settings.json")
            assert setup==r.setup(h,k,i,ids)
            ready=int((q/"result.json").is_file())
            check=int((q/"restart.json").is_file())
            info=dict(mode=k,seed=i)
            stage=dict(**info,setup=digest(q/"settings.json"),receipt=setup["source"],
               fitted="",initial="",raw="",replay="",done=ready,replayed=check,seconds=-1.,repeat=-1.,
               practice=setup["practice"],added=setup["added"],known_only=setup["unaffected"])
            t["sources"].append(stage)
            if not ready:
                assert not check
                continue
            result=read(q/"result.json")
            assert result["settings"]==signature(setup)
            stage.update(raw=digest(q/"result.json"),fitted=result["fitted"],initial=result["initial"])
            saved=read(old.folder(h,k,i)/"fit.json")
            assert result["unchanged"]==r.cell.INPUT-8-len(seen) and saved["parameters"]==result["fitted"]
            out=result["outputs"]
            assert result["totals"]==r.summarize(h,ids,k,i,out)
            if check:
                z=read(q/"restart.json")
                assert z==dict(result=stage["raw"],settings=stage["setup"],counts=signature(result["totals"]))
                stage["replay"]=digest(q/"restart.json")
            for f,key in (("time","seconds"),("repeat","repeat")):
                pt=q/(f+".json")
                if pt.is_file():
                    timing=read(pt)
                    assert timing["seconds"]>0 and timing["result"]==stage["raw"]
                    stage[key]=timing["seconds"]
            for arm in r.ARMS:
                x=out[arm]
                assert (x["weights"]==saved["parameters"])==(arm in ("identity","skip"))
                y=x["drives"]
                before=out["identity"]["drives"]
                summary,rows=r.compare(y,before,ids,arm,k)
                assert result["totals"][arm]==dict(**summary,delta=signature(rows))
                t["pairs"].extend(dict(**info,arm=arm,**z) for z in rows)
                for j,(s,b,a) in enumerate(zip(names,before,y,strict=True)):
                    t["outputs"].append(dict(**info,arm=arm,j=j,length=len(ids[s]),new=sum(u not in seen for u in ids[s]),
                           drive=a,flipped=int((a>0)!=(b>0))))
                stats[k,i,arm]=dict(**info,arm=arm,**summary,replayed=check,batch=x["maximum"],model=x["weights"])
    for (k,i,arm),row in stats.items():
        baseline=stats[k,i,"identity"]
        other=stats.get(("sorted",i,arm))
        gain=row["blind"]-baseline["blind"]
        tested=int(arm=="neutral" and k!="sorted" and row["replayed"] and bool(other and other["replayed"]))
        passed=int(gain>=12 and r.p.gate(row,other,ridge)) if tested else -1
        t["summary"].append(dict(**row,gain=gain,eligible=tested,gate=passed,
                sensitive=int(row["flipped"]>=77) if arm=="rotated" else -1))
    for tag,rows in t.items():
        for z in range(0,len(rows),4350):
            name="turnvoter_"+tag+"_%02d.csv"%(1+z//4350)
            report.output(name,rows[z:z+4350])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("TURNVOTER",len(t["sources"]),len(t["summary"]),len(t["pairs"]))


if __name__=="__main__":
    emit()
