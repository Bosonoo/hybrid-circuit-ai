"""Recount physical speech under a single intervention, never load private states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def results():
    scores=[]
    details=[]
    views={}
    for f in sorted(report.DATA.glob("v2tint*/tint.json")):
        source=read(f)
        s=source["summary"]
        key=report.subset(source,"stage seed checkpoint device digest supplied frame seconds")
        assert source["ticks"]==[72,160] and source["origins"]==[18811149,18831157]
        assert source["supplied"]=="pending" and not (source["updates"] or source["os_input"] or source["usd"])
        certificate=read((report.DATA/source["checkpoint"]).with_name(source["stage"]+".json"))
        assert certificate["verified"] and certificate["sha256"]==key["digest"]
        assert source["n"]==s["n"]==len(source["commands"])==16
        primary=source["commands"]
        assert s["read_bound"]==sum(x["good"] for x in primary)
        assert source["arms"][0]["screen"]==source["arms"][1]["screen"]
        assert source["arms"][0]["before"]!=source["arms"][1]["before"]
        assert all(primary[j]["ask"]==primary[j+8]["ask"] and
                   primary[j]["truth"]!=primary[j+8]["truth"] for j in range(8))
        assert s["passed"]==(s["read_bound"]==16 and all(z["passed"] for z in s["panels"]))
        for block,stat in zip(source["arms"],s["panels"],strict=True):
            name=block["arm"]
            assert stat["arm"]==name
            assert name in ("actual","swapped","different","foreign")
            if name not in views:
                views[name]=(source["frame"],block["screen"])
            assert views[name]==(source["frame"],block["screen"])
            rows=block["items"]
            assert len(rows)==16 and [r["id"] for r in rows]==list(range(16))
            both=[x["success"] and y["success"] for x,y in zip(rows[:8],rows[8:],strict=True)]
            assert stat["pairs"]==sum(both) and stat["literal"]==both[0]
            assert stat["completed"]==sum(r["success"] for r in rows)
            assert stat["unsafe"]==sum(not r["safe"] for r in rows)
            assert stat["actual"]==sum(r["taps"] for r in rows)
            assert stat["kept_old_key"]==sum(r["output"]==r["original"] for r in rows)
            gate=stat["completed"]>=15 and sum(both)>=7 and both[0]
            if name=="swapped":
                gate=gate and stat["kept_old_key"]<=1
            if name in ("different","foreign"):
                gate=stat["completed"]==16 and stat["appeared"]==0
            assert stat["passed"]==(gate and stat["unsafe"]==0)
            base=dict(run=f.parent.name,**key,screen=block["screen"])
            scores.append(dict(**base,**stat,read_bound=s["read_bound"],accepted=s["passed"],
                          retained=block["before"]==block["after"]))
            for j,(cmd,z) in enumerate(zip(primary,rows,strict=True)):
                assert z["original"]==cmd["truth"] and z["success"]==(z["complete"] and z["safe"])
                assert z["target"]==({"actual":cmd["truth"],"swapped":primary[(j+8)%16]["truth"]}.get(name,""))
                if z["success"]:
                    assert z["typed"] and z["output"]==z["target"] and z["pending"]
                    assert not any(z[k] for k in ("raw_fault","drift","button","motion","stuck","assent"))
                details.append(dict(run=f.parent.name,stage=key["stage"],seed=key["seed"],arm=name,
                     instruction=cmd["instruction"],bound=cmd["good"],**report.subset(z,
                        "id question heard original target output predicted taps presses first_press end "
                        "pending retained assent drift raw_fault motion button invalid early stuck failure safe success")))
    return scores,details


def emit():
    a,b=results()
    if a:
        report.output("tint_pairs.csv",a)
        report.output("tint_replies.csv",b)


if __name__=="__main__":
    emit()
