"""FLYVAULTR. Export outcomes and matched training-stream receipts."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvaultr_run as f
from flycontact_scores import report,hashed
from test_flyvaultr_public import grade


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in f.cell.FAMILIES:
            for r in f.d.MODES:
                p=f.site(Path(),i,a,r)
                if not(report.DATA/p/"repeat.json").is_file():continue
                x,y=[report.read(p/(k+".json"))for k in ("fit","repeat")]
                v=x["proof"]
                tag=dict(seed=i,arm=a,route=r)
                assert v==y["proof"]and v["code"]==f.code()and not y["log"]
                assert (v["seed"],v["arm"],v["course_name"])==(i,a,r)
                z=f.ref.site(Path(),i,a,"store_pair")
                q=report.read(z/"repeat.json")["proof"]
                assert hashed(z/"repeat.json")==v["source"]and q["code"]==f.ref.code()
                files=v
                if r=="parent":
                    assert not x["log"]
                    assert all(v["observations"][k]==q["observations"][k]for k in f.d.old.PANELS)
                    files=q
                    key=z
                else:
                    assert f.seal(bytes.fromhex("".join(u["data"]for u in x["log"])))==v["course"]
                    key=p
                for k,l in (("weights","final.pt"),("checkpoint","early.pt")):
                    assert f.seal((report.DATA/key/l).read_bytes())==files[k]
                t["fits"].append(dict(**tag,**{k:v[k]for k in("n","width","version","first","last","course","source")},
                    **{k:files[k]for k in("checkpoint","weights","resume")},
                    scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                    start=v["gates"][0],participant=v["gates"][1],fit=hashed(p/"fit.json"),
                    repeat=hashed(p/"repeat.json"),train=x["train"],total=x["total"],again=y["total"]))
                for row in x["log"]:t["learning"].append(dict(**tag,**row))
                for n,z in sorted(v["observations"].items()):
                    note=dict(**tag,panel=n)
                    t["panels"].append(dict(**note,
                          **{k:z[k]for k in("loss","data","trace","dynamics","steps")},
                          seconds=x["times"][n],again=y["times"][n]))
                    for j,(q,b,g,h)in enumerate(z["marks"]):
                        t["turns"].append(dict(**note,j=j,good=q,first=b,gain=g,drop=h))
                    for j in range(0,len(z["answers"]),12):
                        t["groups"].append(dict(**note,j=j//12,answers=z["answers"][j:j+12],perfect="u"+z["perfect"][j+1:j+13]))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=6000 if k in ("groups","turns")else (650 if k=='panels'else 1550)
        for j in range(0,len(rows),size):
            report.output("flyvaultr_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYVAULTR",len(t["fits"]),t["decision"])


if __name__=="__main__":emit()
