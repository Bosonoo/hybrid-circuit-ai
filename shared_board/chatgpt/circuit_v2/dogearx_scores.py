"""DOGEARX. Verify the missing negative controls and join them to the recorded trials."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import dogearx_run as run
from test_dogearx_public import grade


def sha(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in ("rc","gru"):
            q=run.site(Path(),i,a)
            if not(report.DATA/q/"replay.json").is_file():continue
            x,y=[report.read(q/(k+".json"))for k in ("exam","replay")]
            v=x["proof"]
            assert v==y["proof"]and v["seed"]==i and v["arm"]==a and v["scripts"]==run.scripts()
            p=run.fit.root(Path(),i)/a
            base=report.read(p/"exam.json")["proof"]
            assert base==report.read(p/"replay.json")["proof"]
            assert base["scripts"]==run.old.scripts() and base["policy"]==v["policy"]
            assert sha(p/"exam.json")==v["source"]and sha(p/"replay.json")==v["replay"]
            t["runs"].append(dict(seed=i,arm=a,source=v["source"],replayed=v["replay"],
                exam=sha(q/"exam.json"),replay=sha(q/"replay.json"),policy=v["policy"],fit=v["fit"],
                script=run.w.stamp(v["scripts"]),seconds=x["seconds"],again=y["seconds"]))
            for k,b in v["cases"].items():
                doc=report.read(p/(k+".json"))
                assert sha(p/(k+".json"))==b["case_file"]==base["cases"][k]
                for h,f in (("normal","normal"),("old","substitute")):
                    assert b[h]==run.mark(doc["turns"][f])
                assert b["file"]==run.w.digest(report.DATA/p/(k+"_later.npz"))
                panel,j=k.split("_")
                row=dict(seed=i,arm=a,panel=panel,case=int(j),
                    **{z:f for z,f in b.items()if z not in ("normal","old","extra")})
                for name in ("normal","old","extra"):
                    for field in sorted(b["normal"]):
                        row[name+"_"+field]=b[name].get(field,"")
                t["cases"].append(row)
    grade(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        if v:report.output("dogearx_%s_001.csv"%k,v)
    print("DOGEARX",len(t["cases"]),t["summary"])


if __name__=="__main__":emit()
