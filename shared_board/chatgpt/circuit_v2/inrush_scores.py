"""INRUSH. Reconstruct all forecasts and full written pieces from the saved trajectories."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import knotwork_cases as old
import inrush_run as m
from test_inrush_public import group,ROLES,WAYS


def get(p):
    q=report.read(p)
    return q,report.FILES[p.as_posix()]


def gap(x):
    assert math.isfinite(x)
    return round(x*1000000)


def forecast(t,i,proof):
    p=Path(f"v2roledrop{i}")
    past,first=get(p/"exam.json")
    repeat,second=get(p/"replay.json")
    assert past["proof"]==repeat["proof"]and first==proof["exam"]and second==proof["replay"]
    for a in m.ARMS:
        message=proof["arms"][a]
        source=past["proof"]["tests"][a]
        assert m.w.stamp(source["author"])==message["author"]
        for d in range(4):
            k="return_"+str(d)
            q=message["queries"][k]
            old=source["items"][k]
            assert old["target"]==q["target"]and q["rival"]==old["rival"]
            for f in m.PREFIX:
                result=q["history"][f]
                assert result["sham"]==result["base"]
                assert len({result[u]["memory"]for u in WAYS[:-1]})==1
                if f=="clean":assert result["base"]["facts"]==old["results"]["story_view"]
                tag=dict(seed=i,part="post",arm=a,context=f,role=-1)
                t["proofs"].append(dict(**tag,d=d,initial=m.w.stamp(q["target"]),
                       **{way+s:result[way][s]for way in WAYS for s in ("new","memory","trace")}))
                sig=m.w.stamp(result)[:24]
                for j in range(12):
                    row=dict(**tag,j=d*12+j,receipt=sig)
                    for l,r in enumerate(ROLES):
                        row["want"+r]=q["target"][j][l]
                        row["other"+r]=q["rival"][j][l]
                        for way in WAYS:
                            v=result[way]["facts"]
                            row[way+r]=v["elect"][j][l]
                            row[way+r+"gap"]=gap(v["margin"][j][l])
                    row["charge"]=gap(result["base"]["mass"][j])
                    t["items"].append(row)


def edited(t,i,proof):
    path=Path(f"v2secondpost{i}")
    spec,id0=get(path/"settings.json")
    deck=m.old.c.deck()
    assert id0==proof["setting"]and m.old.c.SIGN(deck)==spec["data"]
    _,voc,codes=old.contacts(report.DATA.resolve(),i)
    assert m.old.c.SIGN(voc)==spec["lex"]
    index={tuple(code):k for k,code in enumerate(codes)}
    assert len(index)==131
    for a in ("delayed","gru"):
        u=proof["arms"][a]
        first,f=get(path/(a+"_exam.json"))
        other,g=get(path/(a+"_replay.json"))
        assert f==other["exam"]==u["exam"]and g==u["replay"]
        for j,(q,z)in enumerate(zip(deck,u["outputs"],strict=True)):
            ref=first["proof"]["outputs"][j]
            assert all(z["base"][key]==ref[key]for key in ("words","ties"))
            assert z["base"]==z["sham"]
            row=dict(seed=i,part="edit",arm=a,context=q["panel"],role=q["role"],j=j,
                     receipt=m.w.stamp(z)[:24],charge=gap(z["base"]["prior"]))
            alt=q["revised"if q["role"]else "initial"]
            for k,r in enumerate(ROLES):
                row["want"+r]=voc.index(q["target"][k])
                row["other"+r]=voc.index(alt[k])
                for way in WAYS:
                    v=z[way]
                    row[way+r]=(-2 if v["ties"][k]else index.get(tuple(v["words"][k]),-1))
                    row[way+r+"gap"]=gap(v["margin"][k])
            t["items"].append(row)


def collect():
    t=defaultdict(list)
    for i in range(1,4):
        p=Path(f"v2inrush{i}")
        if not(report.DATA/p/"replay.json").exists():continue
        a,b=get(p/"exam.json")
        x,y=get(p/"replay.json")
        proof=a["proof"]
        assert proof==x["proof"]and proof["seed"]==i
        assert tuple(proof["ways"])==WAYS==m.WAYS
        assert proof["source"]==m.w.digest(Path(m.__file__))
        t["runs"].append(dict(seed=i,exam=b,replay=y,proof=m.w.stamp(proof),source=proof["source"],
                             origin=proof["forecast"]["exam"],seconds=a["seconds"],again=x["seconds"]))
        forecast(t,i,proof["forecast"])
        edited(t,i,proof["corrections"])
    group(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        n=500 if k=="proofs"else 1500
        for j in range(0,len(v),n):report.output("inrush_%s_%03d.csv"%(k,j//n+1),v[j:j+n])
    print("INRUSH",len(t["runs"]),len(t["items"]),[x for x in t["decision"]if x["arm"]=="twice"])


if __name__=="__main__":emit()
