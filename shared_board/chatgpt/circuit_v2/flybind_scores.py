"""FLYBIND. Retain receipts and indexed answers. Keep activation files outside Git."""
import json,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybind_exam as e
from flybind_exam import tr,cell,c,d,seal,HOLDERS,LEV
from flytale_scores import report,hashed
from test_flybind_public import audit,score,EVENTS,KINDS,ARMS


def reread(p,names):
    x,z=[report.read(p/(label+".json"))for label in names]
    assert x["proof"]==z["proof"]
    attr={s:hashed(p/(s+".json"))for s in names}
    return x,z,dict(attr,seconds=x["seconds"],again=z["seconds"],
            scripts=seal(json.dumps(x["proof"]["code"],sort_keys=True).encode()))


def collect():
    assert KINDS==LEV and set(ARMS)==set(cell.ARMS)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in ARMS:
            for k in c.READERS:
                path=tr.site(Path(),i,k,a)
                if a=="full"or not(report.DATA/path/"repeat.json").is_file():continue
                x,v,notes=reread(path,("fit","repeat"))
                y=x["proof"]
                tag=dict(seed=i,reader=k,arm=a)
                assert tag.items()<=y.items()and y["code"]==tr.code()
                assert seal(json.dumps(x["trace"],sort_keys=True).encode())==y["rows"]
                for f,n in (("cut","cut.pt"),("weights","final.pt")):assert y[f]==seal((report.DATA/path/n).read_bytes())
                t["fits"].append(dict(**{s:r for s,r in y.items()if s!="code"},**notes,checked=v["checked"]))
                for step in x["trace"]:t["learning"].append(dict(**tag,**step))
            path=e.directory(Path(),i,a)
            if not(report.DATA/path/"replay.json").is_file():continue
            x,v,notes=reread(path,("exam","replay"))
            y=x["proof"]
            mark=dict(seed=i,arm=a)
            assert mark.items()<=y.items()and y["code"]==e.versions()
            for h in HOLDERS:
                ref=e.earlier.site(Path(),i,h,"joint")/"replay.json"
                prior=report.read(ref)["proof"]
                assert prior["seed"]==i and prior["arm"]==h and prior["course"]=="joint"
                assert prior["relay"]==y["relays"][h]and y["parent"][h]==hashed(ref)
            t["runs"].append(dict(**mark,**notes,**y["relays"],**y["readers"],
                              **{"source"+h:m for h,m in y["parent"].items()}))
            for name in d.PANELS:
                for j,b in enumerate(y["tables"][name]):
                    size=4 if name in d.OLD else 8
                    for label,z in sorted(b["restart"].items()):
                        assert name=="standard"and j==0
                        assert seal((report.DATA/path/(label+".npy")).read_bytes())==z["file"]
                        t["restart"].append(dict(**mark,mark=label,**z))
                    for k in LEV:
                        r=b["read"][k]
                        assert len(r["errors"])==size
                        for l,stats in enumerate(r["errors"]):
                            who=dict(**mark,reader=k,panel=name,j=j*size+l)
                            t["reports"].append(dict(**who,seen=b["seen"],judge=b["judge"],ticks=b["ticks"],
                                    charge=r["charge"],levels=r["levels"],**dict(zip(EVENTS,stats,strict=True))))
                            for h in HOLDERS:
                                for w in d.WORDS:
                                    q=b["out"]["_".join((k,h,w))]
                                    assert len(q["values"])==size
                                    t["answers"].append(dict(**who,holder=h,side=w,
                                                 values=q["values"][l],history=q["history"],answer=q["answer"]))
    audit(t)
    score(t)
    return t


def emit():
    t=collect()
    for name,rows in t.items():
        sz=900 if name in ("learning","reports","fits","runs")else 1500
        for j in range(0,len(rows),sz):
            report.output("flybind_%s_%03d.csv"%(name,j//sz+1),rows[j:j+sz])
    print("FLYBIND",len(t["fits"]),len(t["runs"]),len(t["answers"]),len(t["decision"]))


if __name__=="__main__":emit()
