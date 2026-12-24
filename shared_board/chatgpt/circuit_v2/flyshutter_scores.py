"""FLYSHUTTER. Report only coded artificial choices and numerical proof hashes."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyshutter_run as lab
from flycontact_scores import report,hashed
from test_flyshutter_public import grade


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in ("slots","tied"):
            p=lab.site(Path(),i,a)
            if not(report.DATA/p/"replay.json").exists():continue
            x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
            v=x["proof"]
            assert y["proof"]==v and (i,a)==(v["seed"],v["arm"]) and v["code"]==lab.code()
            parent=lab.parent.site(Path(),i,a,"store_pair")
            z=report.read(parent/"repeat.json")["proof"]
            assert z==report.read(parent/"fit.json")["proof"] and lab.parent.code()==z["code"]
            assert z["last"]==v["model"]and hashed(parent/"repeat.json")==v["parent"]
            assert lab.seal((report.DATA/parent/"final.pt").read_bytes())==z["weights"]
            t["runs"].append(dict(seed=i,arm=a,model=v["model"],parent=v["parent"],cut=v["cut"],
                scripts=lab.seal(json.dumps(v["code"],sort_keys=True).encode()),
                exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
            for k in lab.MODES:
                tag=dict(seed=i,arm=a,panel=k)
                q=v["observed"][k]
                assert lab.seal((report.DATA/p/(k+".npy")).read_bytes())==q["restart"]
                if k in ("constant","both"):
                    n="farvary"if k=="constant"else"farwaver"
                    assert q["trace"]==z["observations"][n]["trace"]
                t["panels"].append(dict(**tag,**{j:q[j]for j in
                    ("inputs","states","current","restart","suffix","trace","choices","never","steps","loss")},
                    seconds=x["runtime"][k],again=y["runtime"][k]))
                for j,(c,d,e,f)in enumerate(q["marks"]):
                    t["turns"].append(dict(**tag,j=j,good=c,first=d,gain=e,drop=f))
                for j in range(48):
                    t["groups"].append(dict(**tag,j=j,answers=q["answers"][j*12:j*12+12]))
    grade(t)
    return t


def emit():
    t=collect()
    for key,rows in t.items():
        if rows:report.output("flyshutter_%s_001.csv"%key,rows)
    print("FLYSHUTTER",t["decision"])


if __name__=="__main__":emit()
