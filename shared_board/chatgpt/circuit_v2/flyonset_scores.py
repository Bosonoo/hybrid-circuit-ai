"""FLYONSET independent replay receipts, complete public synthetic outputs and contact traces."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyonset_run as f
from flycontact_scores import hashed,report
from test_flyonset_public import grade,MODES,FAMILIES,N


def collect():
    t=defaultdict(list)
    for j,(x,y,w,v)in enumerate(f.panels.deck()):
        t["events"].append(dict(j=j,left="p"+"_".join(map(str,x)),right="p"+"_".join(map(str,y)),
                                dwell="d"+"".join(map(str,w)),pause="s"+"".join(map(str,v))))
    world={}
    for i in (1,2,3):
        for a in FAMILIES:
            p=f.site(Path(),i,a)
            if not (report.DATA/p/"replay.json").is_file():continue
            x,y=[report.read(p/(k+".json"))for k in ("exam","replay")]
            v=x["proof"]
            tag=dict(seed=i,arm=a)
            assert v==y["proof"]and v["code"]==f.scripts()and tag.items()<=v.items()
            path,s=f.prior.origin(Path(),i,a,"match")
            old=report.read(path/"repeat.json")["proof"]
            assert old["code"]==s.code()and old==report.read(path/"fit.json")["proof"]
            assert v["model"]==old["last"]and v["parent"]==hashed(path/"repeat.json")
            assert old["weights"]==f.seal((report.DATA/path/"final.pt").read_bytes())
            t["fits"].append(dict(**tag,**{k:v[k]for k in ("n","live","parent","model")},
                code=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),wall=x["seconds"],again=y["seconds"]))
            for n,q in sorted(v["states"].items()):
                assert f.seal((report.DATA/p/(n+".npy")).read_bytes())==q["file"]
                t["states"].append(dict(**tag,panel=n.split("_")[0],mode=n.split("_")[1],**q))
            for n in N:
                u=v["panels"][n]
                if n not in world:world[n]=f.seal(*f.panels.get(n))
                assert world[n]==u["source"]
                for k in MODES:
                    a0=u["values"][k]
                    q=dict(**tag,mode=k,panel=n)
                    stamp=n+"_"+k
                    t["panels"].append(dict(**q,**{j:u[j]for j in ("times","total","source")},
                        **{j:a0[j]for j in ("traces","history","exact","loss","steps")},
                        seconds=x["times"][stamp],again=y["times"][stamp]))
                    for l,(good,first,gain,drop)in enumerate(a0["marks"]):
                        t["turns"].append(dict(**q,j=l,good=good,first=first,gain=gain,drop=drop))
                    h=a0["answers"]
                    for l in range(0,len(h),12):
                        t["groups"].append(dict(**q,j=l//12,answers=h[l:l+12]))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=6000 if k in ("groups","turns")else 1000
        for j in range(0,len(rows),size):
            report.output("flyonset_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYONSET",len(t["fits"]),t["family"])


if __name__=="__main__":emit()
