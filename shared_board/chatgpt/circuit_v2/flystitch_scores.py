"""Collect paired categorical outcomes and gate checks after exact restart and re-evaluation."""
from pathlib import Path
import sys,json
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import flystitch_run as f
from test_flystitch_public import analyse


def file(p):
    return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for j,s in enumerate(x for pair in f.deck.pairs(96)for x in pair):
        t["events"].append(dict(j=j,changes="p"+"_".join(map(str,s))))
    for a,b in f.TESTS:
        for i in (1,2,3):
            k=dict(seed=i,arm=a,mode=b)
            path=f.place(Path(),i,a,b)
            d=report.DATA/path
            if not(d/"fit.json").exists():continue
            x=report.read(path/"fit.json")
            p=x["proof"]
            assert p["code"]==f.codes() and (i,a,b)==(p["seed"],p["arm"],p["mode"])
            src=f.fold.site(Path(),i)/a
            if a=="balance":src=f.base.site(Path(),i)/a
            if a=="measured":src=f.base.old.site(Path(),i)/a
            old=report.read(src/"repeat.json")["proof"]
            assert old["course"]==p["old"]and file(src/"repeat.json")==p["previous"]
            finished=(d/"repeat.json").is_file()
            t["attempts"].append(dict(**k,fit=file(path/"fit.json"),replayed=int(finished),
                    previous=p["previous"],training=x["training"],elapsed=x["seconds"]))
            if not finished:continue
            y=report.read(path/"repeat.json")
            assert p==y["proof"]and not y["log"]
            assert p["first"]==old["first"]
            if b!="short":
                for name,filekey in (("early.pt","early"),("final.pt","weights")):
                    assert f.seal((d/name).read_bytes())==p[filekey]
                for row in x["log"]:t["steps"].append(dict(**k,**row))
            else:assert not x["log"]
            core={v:p.get(v,"none")for v in ("size","width","first","last","old","new","version","early","weights","recovery")}
            t["fits"].append(dict(**k,**core,parent=old["last"],again=file(path/"repeat.json"),replay=y["seconds"],
                                  scripts=f.seal(json.dumps(p["code"],sort_keys=True).encode())))
            for n in f.deck.LENGTHS:
                r=p["panels"][str(n)]
                h=dict(**k,length=n)
                t["receipts"].append(dict(**h,**{v:r[v]for v in ("tape","choices","evidence","target")},
                     seconds=x["times"][str(n)],again=y["times"][str(n)]))
                for z in r["stats"]:t["sequence"].append(dict(**h,**z))
                assert len(r["final"])==len(r["first"])==1536
                for j in range(128):
                    block=slice(j*12,j*12+12)
                    t["groups"].append(dict(**h,j=j,answers=r["final"][block],first="p"+"_".join(map(str,r["first"][block]))))
    analyse(t)
    return t


def emit():
    t=collect()
    for q,rows in t.items():
        stride=2000 if q in ("groups","steps")else 950
        for j in range(0,len(rows),stride):
            report.output(f"flystitch_{q}_{1+j//stride:03d}.csv",rows[j:j+stride])
    print("FLYSTITCH",len(t["attempts"]),len(t["fits"]),len(t["decision"]))
