"""Trace each accidental new read back to a literal response and saved comparison."""
import sys
from pathlib import Path
import hashlib
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


ROLES=("dog","cat","sister","brother","friend","teacher")


def first(x,y):
    if x==y:
        return None
    return next((idx for idx,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))


def trials(row,kind,number,context):
    s={}
    keys=("normal","muted","parent")
    for k in keys:
        s[k]=row[k]==row["wanted"]
    diff=first(row["normal"],row["muted"])
    reads=[r for r in row["events"] if r["read"]]
    for tag in ("events","blocked_events"):
        assert [x["step"] for x in row[tag]]==sorted(set(x["step"] for x in row[tag]))
        assert all(x["peak"]>.45 and x["role"] in ROLES for x in row[tag])
    if diff is not None:
        assert reads
    return dict(group=kind,index=number,prompt=context,**s,
        lost=s["parent"] and not s["normal"],regained=s["parent"] and not s["normal"] and s["muted"],
        cost=s["normal"] and not s["muted"],read=bool(reads),first_change=diff,
        expected=row["wanted"],said=row["normal"],off=row["muted"],previous=row["parent"],
        contact=reads[0]["role"] if reads else None,tip=reads[0]["context"] if reads else None,
        current=reads[0]["peak"] if reads else None,after=reads[0]["next"] if reads else None)


def emit():
    details=[]
    totals=[]
    splits={}
    for p in sorted(report.DATA.glob("v2crosstalk*/crosstalk.json")):
        root=Path(p.parent.name)
        d=report.read(root/p.name)
        cfg=report.read(root/"settings.json")
        assert all(cfg[k]==v for k,v in d.items() if k!="seconds")
        assert d["origin"]==21131087 and d["trials"]==96
        assert not (d["repeat"] or d["os_input"] or d["usd"] or d["updates"])
        assert d["device"]=="cpu"
        seed=d["seed"]
        title=d["stage"]
        source=report.read(Path(d["checkpoint"]).parent/(title+".json"))
        assert source["sha256"]==d["sha256"] and source["seed"]==seed and source["verified"]
        if title!="trailline":
            line=report.read(Path(source["parent"]).parent/"trailline.json")
            assert title=="deferafter_late" and line["sha256"]==source["source"]
        else:
            line=source
        assert line["source"]==d["dock"]
        header=dict(run=root.name,seed=seed,method=title)
        records=[]
        fixture=report.read(root/"fixture.json")
        assert len(fixture)==12
        for j,row in enumerate(fixture):
            assert row["i"]==j
            r=trials(row,"old",j,row["prompt"])
            if r["contact"]:
                r["stored"]=row["names"][r["contact"]]
            records.append(r)
        cases=cfg["groups"]
        assert len(cases)==24
        assert len({v for x in cases for v in x["values"]})==96
        assert d["proof"]==hashlib.sha256(json.dumps(cases,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        assert splits.setdefault("proof",d["proof"])==d["proof"]
        for j,g in enumerate(cases):
            data=report.read(root/f"match_{j:02d}.json")
            assert g["role"]==ROLES[j//4] and g["size"]==(3,4,6,7)[j%4]
            for k in ("words","picture"):
                assert len(data[k])==4
                for i,row in enumerate(data[k]):
                    wanted="Your "+g["role"]+"'s name is "+g["values"][i]+"."
                    assert row["wanted"]==(wanted if k=="words" else g["wanted"])
                    s=trials(row,k,4*j+i,g["role"] if k=="words" else g["picture"])
                    s["stored"]=data["names"][i]
                    s["lesson"]=g["values"][i]
                    records.append(s)
        for kind in ("old","picture","words"):
            group=[x for x in records if x["group"]==kind]
            check=[(x["index"],x["expected"],x["previous"]) for x in group]
            assert splits.setdefault((seed,kind),check)==check
            fields=("normal","muted","parent","lost","regained","cost","read")
            scores={k:sum(x[k] for x in group) for k in fields}
            totals.append(dict(**header,group=kind,n=len(group),**scores,proof=d["proof"],sha256=d["sha256"],
                               parent_hash=d["dock"],seconds=d["seconds"]))
        details.extend(dict(**header,**r) for r in records)
    if totals:
        report.output("crosstalk_scores.csv",totals)
        report.output("crosstalk_replies.csv",details)


if __name__=="__main__":
    emit()
