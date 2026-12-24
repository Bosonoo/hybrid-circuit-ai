"""FLYVAULT. Store only reproducible artificial events, diagnostics and receipts."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvault_run as f
import report
from test_flyvault_public import grade


def hashed(p):
    return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for n in (12,96):
        for j,(x,y,w,g)in enumerate(f.d.build(n)):
            t["events"].append(dict(n=n,j=j,left="p"+"_".join(map(str,x)),right="p"+"_".join(map(str,y)),
                                  dwell="d"+"".join(map(str,w)),pause="s"+"".join(map(str,g))))
    for i in (1,2,3):
        for a in f.cell.FAMILIES:
            for r in f.cell.ARMS:
                p=f.site(Path(),i,a,r)
                if not(report.DATA/p/"repeat.json").is_file():continue
                x,y=[report.read(p/(k+".json"))for k in ("fit","repeat")]
                v=x["proof"]
                tag=dict(seed=i,arm=a,route=r)
                assert v==y["proof"] and v["code"]==f.code()and tag.items()<=v.items() and not y["log"]
                for k,l in (("weights","final.pt"),("checkpoint","early.pt")):
                    assert f.seal((report.DATA/p/l).read_bytes())==v[k]
                assert f.seal(bytes.fromhex("".join(u["data"]for u in x["log"])))==v["course"]
                ref=Path(f"v2flycontact{i}")/a/"ordinary"/"fit.json"
                old=report.read(ref)
                assert [z["shown"]for z in old["log"]]==[z["shown"]for z in x["log"]]
                t["fits"].append(dict(**tag,**{k:v[k]for k in
                   ("n","width","version","first","last","course","checkpoint","weights","resume")},
                   scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                   start=v["gates"][0],participant=v["gates"][1],lessons=hashed(ref),fit=hashed(p/"fit.json"),
                   repeat=hashed(p/"repeat.json"),train=x["train"],total=x["total"],again=y["total"]))
                for row in x["log"]:t["learning"].append(dict(**tag,**row))
                for n,z in sorted(v["observations"].items()):
                    note=dict(**tag,panel=n)
                    t["panels"].append(dict(**note,perfect="m"+format(int(z["perfect"][1:],2),"0%dx"%((len(z["perfect"])-1)//4)),
                          **{k:z[k]for k in("loss","data","trace","dynamics","steps")},
                          seconds=x["times"][n],again=y["times"][n]))
                    for j,(q,b,g,h)in enumerate(z["marks"]):
                        t["turns"].append(dict(**note,j=j,good=q,first=b,gain=g,drop=h))
                    for j in range(0,len(z["answers"]),12):
                        t["groups"].append(dict(**note,j=j//12,answers=z["answers"][j:j+12]))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=6000 if k in ("groups","turns")else (650 if k=='panels'else 1550)
        for j in range(0,len(rows),size):
            report.output("flyvault_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYVAULT",len(t["fits"]),t["decision"])


if __name__=="__main__":emit()
