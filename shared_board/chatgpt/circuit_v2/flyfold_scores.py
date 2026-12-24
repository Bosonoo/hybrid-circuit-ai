"""FLYFOLD. Join public held predictions to the previous fits and verified restarts."""
from collections import defaultdict
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyfold_run as f
import report
from test_flyfold_public import assess


def hashed(k):return report.FILES[k.as_posix()]


def collect():
    t=defaultdict(list)
    for n in f.d.PANELS:
        for j,q in enumerate(e for pairs in f.d.pairs(n)for e in pairs):
            t["events"].append(dict(panel=n,j=j,changes="p"+"_".join(map(str,q))))
    for i in (1,2,3):
        for a in f.ALL:
            site=f.site(Path(),i)/a
            if not (report.DATA/site/"repeat.json").is_file():continue
            x,y=[report.read(site/(n+".json")) for n in ("fit","repeat")]
            v=x["proof"]
            assert v==y["proof"] and v["seed"]==i and v["arm"]==a and v["code"]==f.codes()
            own=a in f.c.NEW
            base=f.old.site(Path(),i,"local"if own else a)
            ev=report.read(base/"fit.json")["proof"]
            assert ev==report.read(base/"replay.json")["proof"] and v["course"]==ev["course"]
            if own:
                for k,s in (("weights","final.pt"),("checkpoint","early.pt")):
                    assert v[k]==f.seal((report.DATA/site/s).read_bytes())
                assert v["last"]==x["log"][-1]["end"]
                assert f.seal(bytes.fromhex("".join(q["data"]for q in x["log"])))==v["course"]
                macs=f.c.WORK[a]
            else:
                assert v["last"]==ev["endpoint"] and v["weights"]==ev["last"] and not x["log"]
                macs={"slots":6*(9*16+16*3),"gru5":315,"gru49":3*49*65+6*49}.get(
                          a,18*(9*16+16*3)+30*(7*12+12*3)+2*18*30)
            for j in x["log"]:t["steps"].append(dict(seed=i,arm=a,**j))
            t["fits"].append(dict(**{k:v[k]for k in ("seed","arm","width","n","first","last",
                 "checkpoint","weights","course","version","resume")},trained=int(own),macs=macs,
                 fit=hashed(site/"fit.json"),replay=hashed(site/"repeat.json"),parent=hashed(base/"fit.json"),
                 scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),total=x["seconds"],training=x["train"],
                 again=y["seconds"]))
            for k,q in v["panels"].items():
                t["outputs"].append(dict(seed=i,arm=a,panel=k,**q,seconds=x["times"][k],again=y["times"][k]))
    assess(t)
    return t


def emit():
    t=collect()
    for k,records in t.items():
        for j in range(0,len(records),900):
            report.output("flyfold_%s_%03d.csv"%(k,1+j//900),records[j:j+900])
    print("FLYFOLD",len(t["fits"]),t["decision"])


if __name__=="__main__":emit()
