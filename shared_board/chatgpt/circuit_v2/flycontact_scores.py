"""FLYCONTACT. Store only reproducible artificial events, diagnostics and receipts."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flycontact_run as f
import report
from test_flycontact_public import assess,MEASURES


def hashed(p):
    return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    for j,(x,y,w)in enumerate(f.d.plans()):
        t["events"].append(dict(j=j,first="p"+"_".join(map(str,x)),second="p"+"_".join(map(str,y)),
                                  width="d"+"".join(map(str,w))))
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
                if r=="ordinary":
                    earlier=f.parent.site(Path(),i,a,"varied")
                    if (report.DATA/earlier/"repeat.json").exists():
                        before,again=[report.read(earlier/(n+".json"))for n in ("fit","repeat")]
                        assert before["proof"]==again["proof"]
                        assert v["last"]==before["proof"]["last"] and before["log"]==x["log"]
                        t["controls"].append(dict(**tag,parent=hashed(earlier/"repeat.json"),same=1))
                t["fits"].append(dict(**tag,**{k:v[k]for k in
                   ("n","width","version","first","last","course","checkpoint","weights","resume")},
                   scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                   base_mac=MEASURES[a][2],link_mac=36*int(r!="ordinary"),fit=hashed(p/"fit.json"),
                   repeat=hashed(p/"repeat.json"),train=x["train"],total=x["total"],again=y["total"]))
                for row in x["log"]:t["learning"].append(dict(**tag,**row))
                for n,z in sorted(v["observations"].items()):
                    note=dict(**tag,panel=n)
                    t["panels"].append(dict(**note,**{k:z[k]for k in("loss","data","trace","dynamics","steps")},
                          seconds=x["times"][n],again=y["times"][n]))
                    for j,(q,b,g,h)in enumerate(z["marks"]):
                        t["turns"].append(dict(**note,j=j,good=q,first=b,gain=g,drop=h))
                    for j in range(0,len(z["answers"]),12):
                        t["groups"].append(dict(**note,j=j//12,answers=z["answers"][j:j+12]))
    assess(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=6000 if k in ("groups","turns")else 1650
        for j in range(0,len(rows),size):
            report.output("flycontact_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYCONTACT",len(t["fits"]),t["decisions"])


if __name__=="__main__":emit()
