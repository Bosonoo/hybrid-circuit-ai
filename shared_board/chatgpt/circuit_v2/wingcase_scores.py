"""WINGCASE. Keep only aggregate activity on each competing write and signed receipts."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wingcase_run as lab
from test_wingcase_public import FIELDS,compare


def fp(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        p=lab.site(Path(),i)
        if not (h/p/"replay.json").is_file():continue
        x,y=[report.read(p/(k+".json"))for k in ("exam","replay")]
        v=x["proof"]
        assert v==y["proof"] and v["scripts"]==lab.scripts() and v["seed"]==i and len(v["data"])==4
        for k,d in sorted(v["data"].items()):
            a,b=d["kind"],d["panel"]
            assert k==a+"_"+b and d["seed"]==i
            src=lab.r.paths(Path(),a,i,"crowd",b,"contrast")
            parent=report.read(src)
            assert d["file"]==fp(src) and d["trace"]==lab.r.digest((h/src).with_suffix(".npz"))
            assert all(parent[k]==d[k]for k in ("trace","evidence"))
            assert lab.r.digest(h/src.parent/"parameters.f32")==d["weights"]
            z=dict(seed=i,kind=a,panel=b)
            t["runs"].append(dict(**z,source=d["file"],exam=fp(p/"exam.json"),replay=fp(p/"replay.json"),
                 script=lab.r.signature(v["scripts"]),seconds=x["seconds"],repeat=y["seconds"],
                 **{l:d[l]for l in ("weights","hand","trace","evidence","complete","residual")}))
            for j in range(256):
                t["visits"].append(dict(**z,j=j,valid=d["valid"][j],
                       **{k+"_"+name:d[v][u][j]for u,name in enumerate("ab")for k,v in
                         (("choose","chosen"),("hit","correct"),("valid","executed"),("gap","again"))}))
                for lesson,data in enumerate(d["steps"]):
                    t["steps"].append(dict(**z,j=j,lesson=lesson,**dict(zip(FIELDS,data[j],strict=True))))
    compare(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),2800):
            report.output("wingcase_%s_%03d.csv"%(k,1+j//2800),rows[j:j+2800])
    print("WINGCASE",len(t["runs"]),t["summary"])


if __name__=="__main__":emit()
