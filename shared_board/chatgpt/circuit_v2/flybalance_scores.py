"""FLYBALANCE. Export all attempts, numerical schedule and predictions without source material."""
from pathlib import Path
import sys
import json
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import flybalance_run as f
from test_flybalance_public import assess


def sha(path):
    return report.FILES[path.as_posix()]


def build():
    t=defaultdict(list)
    for n in f.deck.PANELS:
        for j,v in enumerate(x for pair in f.deck.pairs(n)for x in pair):
            t["events"].append(dict(panel=n,j=j,changes="p"+"_".join(map(str,v))))
    for i in (1,2,3):
        for a in f.CONTROLS:
            root=f.site(Path(),i)/a
            if not (report.DATA/root/"fit.json").exists():continue
            key=dict(seed=i,arm=a)
            x=report.read(root/"fit.json")
            p=x["proof"]
            assert p["code"]==f.scripts()and (p["seed"],p["arm"])==(i,a)
            source=f.old.site(Path(),i)/("measured"if a in f.cell.ARMS else a)
            q=report.read(source/"repeat.json")["proof"]
            assert p["header"]==q["header"] and p["course"]==q["course"]
            done=(report.DATA/root/"repeat.json").is_file()
            t["attempts"].append(dict(**key,fit=sha(root/"fit.json"),replayed=int(done),
                     source=sha(source/"repeat.json"),seconds=x["seconds"],training=x["training"]))
            if not done:continue
            y=report.read(root/"repeat.json")
            assert y["proof"]==p and not y["log"]
            if a in f.cell.ARMS:
                assert x["log"][-1]["end"]==p["last"]
                assert len(x["log"])==512
                assert f.seal(bytes.fromhex("".join(u["data"]for u in x["log"])))==p["course"]
                for k,z in (("checkpoint","early.pt"),("weights","final.pt")):
                    assert f.seal((report.DATA/root/z).read_bytes())==p[k]
                for row in x["log"]:t["steps"].append(dict(**key,**row))
            else:
                assert p["donor"]==q["last"]==p["last"] and not x["log"]
            t["fits"].append(dict(**key,fit=sha(root/"fit.json"),again=sha(root/"repeat.json"),
                    first=p["first"],last=p["last"],course=p["course"],machine=p["version"],
                    n=p["n"],width=p["width"],replay=y["seconds"],start=p.get("checkpoint","none"),
                    final=p.get("weights","none"),restored=p.get("resume","none"),
                    scripts=f.seal(json.dumps(p["code"],sort_keys=True).encode())))
            for d,z in enumerate(p["stats"]):t["wiring"].append(dict(**key,direction=d,**z))
            for n,r in sorted(p["panels"].items()):
                t["outputs"].append(dict(**key,panel=n,**r,time=x["times"][n],again=y["times"][n]))
    assess(t)
    return t


def emit():
    t=build()
    for k,v in t.items():
        for j in range(0,len(v),800):
            report.output("flybalance_%s_%03d.csv"%(k,j//800+1),v[j:j+800])
    print("FLYBALANCE",len(t["attempts"]),len(t["fits"]),t["decision"])


if __name__=="__main__":emit()
