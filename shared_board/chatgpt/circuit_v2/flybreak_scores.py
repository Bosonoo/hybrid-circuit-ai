"""FLYBREAK. Checkpoint and replay reconciliation. Compact public decisions."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybreak_run as f
from test_flybreak_public import assess
import report


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in f.ARMS:
            src=f.site(Path(),i,a)
            if not(report.DATA/src/"replay.json").exists():continue
            first,again=[report.read(src/(q+".json"))for q in ("exam","replay")]
            v=first["proof"]
            assert v==again["proof"]and v["seed"]==i and v["arm"]==a and v["code"]==f.code()
            base=f.p.r.site(Path(),i,a)
            p,q=[report.read(base/(u+".json"))["proof"]for u in ("fit","replay")]
            assert p==q and p["endpoint"]==v["parent"]and p["scripts"]==f.p.r.codes()
            assert p["last"]==f.seal((report.DATA/base/"final.pt").read_bytes())
            if a in f.p.ARMS:
                past=f.p.path(Path(),i,a)
                z,h=[report.read(past/(u+".json"))["proof"]for u in ("exam","replay")]
                assert z==h and z["trials"]["long"]["trace"]==v["trace"] and z["code"]==f.p.code()
            assert len(v["turns"])==25 and set(v["end"])==set(v["evidence"])==set(f.EXAMS)
            assert all(len(x)==768 for x in v["turns"]+list(v["end"].values()))
            t["fits"].append(dict(**{k:v[k]for k in ("seed","arm","trace","input","target","parent")},
                scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),**v["activity"],
                exam=report.FILES[(src/"exam.json").as_posix()],replay=report.FILES[(src/"replay.json").as_posix()],
                evidence=f.seal(json.dumps(v["evidence"],sort_keys=True).encode()),
                seconds=first["seconds"],again=again["seconds"]))
            for j in range(768):
                t["traces"].append(dict(seed=i,arm=a,j=j,route="p"+"".join(v["turns"][k][j] for k in range(25)),
                                         end="p"+"".join(v["end"][k][j] for k in f.EXAMS)))
    assess(t)
    return t


def emit():
    t=collect()
    for k,lines in t.items():
        for j in range(0,len(lines),4000):
            report.output("flybreak_%s_%03d.csv"%(k,1+j//4000),lines[j:j+4000])
    print("FLYBREAK",len(t["fits"]),len(t["traces"]))


if __name__=="__main__":emit()
