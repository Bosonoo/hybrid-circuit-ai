"""FLYTALE. Only fixed-vocabulary choice strings, counts and proof digests leave the lab."""
import json,sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_exam as lab
from flytale_exam import r,c,d,seal
from flycontact_scores import report,hashed
from test_flytale_public import grade,SPEC,SETS,MODES


def compact(t,mark,v,index):
    data=v["data"]
    n=v["events"]+1
    assert len(data)==48
    for j in range(4):
        row=data[12*j:12*j+12]
        code=lambda col:"".join("abcdefx"[q[col]]for q in row)
        total=lambda col:sum(q[col] for q in row)
        def earliest(k,width):
            return min((q[k]for q in row if q[k]<width),default=-1)
        t["groups"].append(dict(**mark,j=4*index+j,
            target=code(0),answer=code(1),before=code(2),
            start=total(3),opening=total(4),events=total(5),kinds=total(6),people=total(7),
            extra=total(8),quiet=sum(x[8]==0 for x in row),
            clear=sum(x[9]==v["length"]for x in row),always=sum(x[10]==n for x in row),
            fault=earliest(9,v["length"]),miss=earliest(10,n),steps=total(11)))


def collect():
    t=defaultdict(list)
    assert tuple(c.READERS)==tuple(SPEC)
    assert d.PANELS==SETS and set(lab.MODES)==set(MODES)
    for i in (1,2,3):
        names={}
        for reader in c.READERS:
            p=r.site(Path(),i,reader)
            if not(report.DATA/p/"repeat.json").is_file():continue
            x,y=[report.read(p/(k+".json"))for k in ("fit","repeat")]
            z=x["proof"]
            key=dict(seed=i,reader=reader)
            assert z==y["proof"]and z["code"]==r.code()and key.items()<=z.items()
            assert len(x["trace"])==r.N and seal(json.dumps(x["trace"],sort_keys=True).encode())==z["rows"]
            for k,j in [("weights","final.pt"),("cut","cut.pt")]:assert seal((report.DATA/p/j).read_bytes())==z[k]
            t["fits"].append(dict(**{k:v for k,v in z.items()if k!="code"},
                scripts=seal(json.dumps(z["code"],sort_keys=True).encode()),checked=y["checked"],
                fit=hashed(p/"fit.json"),repeat=hashed(p/"repeat.json"),seconds=x["seconds"],again=y["seconds"]))
            names[reader]=z["last"]
            for u in x["trace"]:t["learning"].append(dict(**key,**u))
        for a,owner in c.OWN.items():
            p=lab.site(Path(),i,a)
            if not(report.DATA/p/"replay.json").is_file():continue
            x,y=[report.read(p/(k+".json"))for k in ("exam","replay")]
            z=x["proof"]
            base=lab.history.parent.site(Path(),i,a,"store_pair")/"repeat.json"
            proof=report.read(base)["proof"]
            key=dict(seed=i,arm=a)
            assert z==y["proof"]and z["code"]==lab.fingerprint()and key.items()<=z.items()
            assert proof["last"]==z["relay"]and hashed(base)==z["ref"]and names==z["readers"]
            t["runs"].append(dict(**key,**names,relay=z["relay"],ref=z["ref"],core=proof["n"],capacity=proof["width"],
                n=proof["n"]+SPEC[owner][0],width=proof["width"]+SPEC[owner][1],
                scripts=seal(json.dumps(z["code"],sort_keys=True).encode()),exam=hashed(p/"exam.json"),
                replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
            assert len(z["views"])==len(d.PANELS)*len(lab.MODES)
            for panel in d.PANELS:
                for mode in lab.MODES:
                    mark=dict(**key,panel=panel,mode=mode)
                    for j,v in enumerate(z["views"][panel+"_"+mode]):
                        stamp=dict(**mark,j=j)
                        t["blocks"].append(dict(**stamp,**{k:v[k]for k in
                            ("length","events","seen","judge","reader","levels","states","answers")},
                            result=seal(json.dumps(v["data"],sort_keys=True).encode())))
                        assert bool(v["resume"])==(panel=="contrast"and j==0 and mode!="ideal")
                        if v["resume"]:
                            assert seal((report.DATA/p/(mode+".npy")).read_bytes())==v["resume"]["file"]
                            t["restore"].append(dict(**stamp,**v["resume"]))
                        compact(t,mark,v,j)
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=1100 if k in ("learning","blocks")else 3500
        for j in range(0,len(rows),size):
            report.output("flytale_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYTALE",len(t["fits"]),len(t["runs"]),t["compare"])


if __name__=="__main__":emit()
