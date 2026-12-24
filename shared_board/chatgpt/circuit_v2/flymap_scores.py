"""FLYMAP. Export trial receipts and aggregate contact counts, no source tables."""
import sys,json,hashlib
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import flymap_run as f
import test_flymap_public as grade


def collect():
    t=defaultdict(list)
    for n in f.deck.PANELS:
        for j,v in enumerate(x for group in f.deck.cases(n)for x in group):
            t["events"].append(dict(panel=n,j=j,changes="p"+"_".join(map(str,v))))
    for i in (1,2,3):
        for a in grade.ALL:
            root=f.site(Path(),i)/a
            if not (report.DATA/root/"repeat.json").exists():continue
            x,y=[report.read(root/(n+".json"))for n in ("fit","repeat")]
            v=x["proof"]
            assert v==y["proof"] and (i,a)==(v["seed"],v["arm"]) and v["code"]==f.codes()
            assert v["header"]["order"]==f.wire.ORDER and v["header"]["removed"]==[228,263]
            assert v["header"]["tables"]==[
                "cdb0e1599dee2bc50b1810ebc4e25ca65ae5ba526c5e439c412331e3f0978ab9",
                "b7b9b2fa4b1b81391c9806529970efafe2be394888fa055aa4a307caeca38be3"]
            if a in grade.NEW:
                for k,name in (("weights","final.pt"),("checkpoint","early.pt")):
                    assert f.seal((report.DATA/root/name).read_bytes())==v[k]
                assert v["last"]==x["log"][-1]["end"]
                assert v["course"]==f.seal(bytes.fromhex("".join(j["data"]for j in x["log"])))
            else:
                assert not x["log"]
                src=(f.fold.site(Path(),i)/a)if a in grade.OLD else root.parent/"measured"
                prior=report.read(src/"fit.json")["proof"]
                assert prior["course"]==v["course"] and v["donor"]==prior["last"]
                assert (a=="sham" or v["last"]==v["donor"])
            common=dict(seed=i,arm=a)
            for row in x["log"]:t["steps"].append(dict(**common,**row))
            for j,h in enumerate(v["stats"]):t["wiring"].append(dict(**common,direction=j,**h))
            for k,r in v["panels"].items():
                t["outputs"].append(dict(**common,panel=k,**r,seconds=x["times"][k],repeat=y["times"][k]))
            t["fits"].append(dict(**common,**{k:v[k]for k in ("n","width","first","last","course","version")},
                        checkpoint=v.get("checkpoint","none"),trained=v.get("weights","none"),
                        restart=v.get("resume","none"),source=v.get("donor","none"),
                        training=x["training"],elapsed=x["seconds"],recheck=y["seconds"],
                        scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                        adapter=hashlib.sha256(Path(f.__file__).with_name("flymap_recheck.py").read_bytes()).hexdigest(),
                        evidence=f.seal(json.dumps(v["header"],sort_keys=True).encode()),
                        fit=report.FILES[(root/"fit.json").as_posix()],
                        repeat=report.FILES[(root/"repeat.json").as_posix()]))
    grade.assess(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),800):
            report.output("flymap_%s_%03d.csv"%(k,1+j//800),v[j:j+800])
    print("FLYMAP",len(t["fits"]),t["decision"])
    for r in t["panels"]:
        if r["panel"]in ("fresh","double"):
            print(r["seed"],r["arm"],r["panel"],r["complete"])


if __name__=="__main__":emit()
