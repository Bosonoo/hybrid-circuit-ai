"""LASTSAY. Only anonymous measurements leave the research tree."""
from pathlib import Path
import sys
from collections import defaultdict
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from lastsay_totals import ARMS,tally
from lastsay_run import files,w,site,c,basis


def study(t,i):
    root=site(Path("."),i)
    if not (report.DATA/root/"replay.json").exists():return
    runs=[report.read(root/(name+".json"))for name in ("exam","replay")]
    q=runs[0]["proof"]
    assert runs[1]["proof"]==q and q["info"]["methods"]==files()
    z=q["info"]
    assert z["seed"]==i and z["count"]==basis.COUNT and tuple(c.ALL)==ARMS
    parent=Path(f"v2keepword{i}")
    known=report.read(parent/"rc_paired.json")
    source=report.read(parent/"replay.json")["proof"]
    assert z["source"]==report.FILES[(parent/"replay.json").as_posix()]
    assert z["earlier"]==source["runs"]["rc_paired"]==report.FILES[(parent/"rc_paired.json").as_posix()]
    assert z["parent"]==known["training"]["trained"]
    rows=report.read(root/"items.json")
    words=report.read(root/"words.json")
    assert q["identities"]==report.FILES[(root/"items.json").as_posix()]
    assert q["lexicon"]==report.FILES[(root/"words.json").as_posix()]
    assert z["tests"]==w.stamp(rows)and z["lex"]==w.stamp(words)and len(words)==z["words"]
    assert len(rows)==3740 and set(q["results"])==set(ARMS)
    t["study"].append(dict(seed=i,**{k:z[k]for k in
       ("source","earlier","parent","tests","lex","words","exposure","original","paired","unique","steps","batch","count","rate")},
       exam=report.FILES[(root/"exam.json").as_posix()],replay=report.FILES[(root/"replay.json").as_posix()],
       code=w.stamp(files()),research=w.stamp(z["inputs"])))
    cases=[dict(seed=i,j=j,**row)for j,row in enumerate(rows)]
    for a in ARMS:
        ref=root/(a+".json")
        r=report.read(ref)
        assert q["results"][a]==report.FILES[ref.as_posix()]
        old=a=="paired"
        file=parent/"rc_paired.f32"if old else root/(a+".f32")
        assert r["trained"]==w.digest(report.DATA/file)
        assert (r["live"]==r["trained"])==old and len(r["trace"])==(0 if old else 512)
        assert not r["test"]["diff"]and r["test"]["delta"]<=.0001
        detail=r["active"]
        t["runs"].append(dict(seed=i,arm=a,initial=r["live"],trained=r["trained"],**detail,
                   gap=r["test"]["logits"],error=r["test"]["delta"],raw=q["results"][a],
                   seconds=runs[0]["elapsed"][a],replay=runs[1]["elapsed"][a]))
        for j,(v,g,u)in enumerate(r["trace"]):
            assert 0<=u<=64 and math.isfinite(v)and math.isfinite(g)
            t["steps"].append(dict(seed=i,arm=a,j=j,loss=v,norm=g,right=u))
        for row,stamp,v in zip(cases,r["tokens"],r["test"]["outputs"],strict=True):
            assert len(v)==3 and all(0<=u<=1 for u in v)and abs(sum(v)-1)<.00001
            row[a+"_type"]=v.index(max(v))
            row[a+"_hold"]=v[0]
            if a in ("piece","lower","word"):
                row[a+"_n"]=stamp["n"]
                row[a+"_oov"]=stamp["oov"]
            if a=="word":
                row["word_bag"]=stamp["bag"]
                row["word_input"]=stamp["ident"]
    t["cases"].extend(cases)
    tally(t,i)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    t=results()
    for label,rows in t.items():
        for j in range(0,len(rows),1200):
            report.output(f"lastsay_{label}_{1+j//1200:02d}.csv",rows[j:j+1200])
    print("LASTSAY",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
