"""Check first clipping, output differences and scale controls from every tape."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def audit(folder):
    run=folder.parent.name
    meta=report.read(run+"/headroom.json")
    assert meta["origin"]==21241107 and not (meta["updates"] or meta["os_input"] or meta["usd"])
    origin=report.read(meta["reference"]+"/offgrid.json")
    assert meta["sha256"]==origin["parents"]["boundary"]["sha256"]
    proof={(row["order"],row["clock"],row["arm"]):row for row in origin["panels"] if row["version"]=="boundary"}
    data={}
    output=[]
    assert len(meta["panels"])==23*12
    for row in meta["panels"]:
        case=(row["track"],row["order"],row["clock"])
        if case not in data:
            raw=report.read(run+"/"+"_".join(case)+".json")
            data[case]=raw
        assert data[case]["proof"]==row["proof"]
        tape={(x["arm"],x["intervention"]):x["items"] for x in data[case]["runs"]}
        assert len(tape)==12
        z=tape[row["arm"],row["intervention"]]
        orig=tape[row["arm"],"native"]
        assert len(z)==128
        if case[0]=="offgrid" and row["intervention"]=="native":
            base=proof[case[1],case[2],row["arm"]]
            assert all(base[k]==v for k,v in row.items() if k in base)
        clips=[x["first"] for x in z if x["first"]>=0]
        assert len(clips)==row["cases"] and min(clips,default=None)==row["earliest"]
        movement=0
        for x,y in zip(z,orig,strict=True):
            assert x["target"]==y["target"]
            assert x["within"]==all(t is not None and abs(t)<=20 for t in x["offset"])
            assert x["count"]==(x["prediction"][0]==x["target"][0])
            assert x["distance"]==(x["prediction"][1]==x["target"][1])
            if row["intervention"]=="quarter" and y["first"]<0:
                assert x==y
            movement+=int(x["offset"]!=y["offset"])
        keys={"within":"both","count":"count","distance":"distance"}
        metrics={}
        for t,k in keys.items():
            right=sum(x[t] for x in z)
            assert row[k]==right
            metrics["gain_"+k]=right-sum(x[t] for x in orig)
            metrics["new_losses_"+k]=sum(not x[t] and y[t] for x,y in zip(z,orig,strict=True))
        accepted=(row["both"]>=.8*128 and min(row["count"],row["distance"])>=.9*128
                   and min(metrics["gain_"+k] for k in keys.values())>=-.01*128)
        output.append(dict(run=run,seed=meta["seed"],sha256=meta["sha256"],changed_deadlines=movement,
             met=accepted,**metrics,**row))
    assert len(data)==23
    return output


def emit():
    rows=[]
    summary=[]
    for p in sorted(report.DATA.glob("v2*/headroom.json")):
        deck=audit(p)
        rows.extend(deck)
        groups={}
        for x in deck:
            key=(x["arm"],x["track"],x["order"],x["intervention"])
            groups.setdefault(key,[]).append(x)
        for (arm,track,order,kind),parts in groups.items():
            marks={k:sum(r[k] for r in parts) for k in ("n","cases","both","count","distance","met",
                   "new_losses_both","new_losses_count","new_losses_distance","changed_deadlines")}
            summary.append(dict(run=parts[0]["run"],seed=parts[0]["seed"],track=track,
                           order=order,arm=arm,intervention=kind,panels=len(parts),**marks))
    if rows:
        report.output("headroom_panels.csv",rows)
        report.output("headroom_totals.csv",summary)
        print(len(rows),"panels checked")


if __name__=="__main__":
    emit()
