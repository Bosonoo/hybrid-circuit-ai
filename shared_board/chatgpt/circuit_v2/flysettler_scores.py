"""FLYSETTLER. Join only replay-verified duration courses to the frozen original."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flysettler_run as f
import report
from test_flysettler_public import assess,MEASURES


def hashed(p):
    return report.FILES[p.as_posix()]


def parent(i,a):
    p=f.ref.site(Path(),i,a,"match")
    x,y=[report.read(p/(n+".json"))["proof"]for n in ("fit","repeat")]
    assert x==y and x["arm"]==a and x["seed"]==i and x["objective"]=="match"
    assert x["code"]==f.ref.code()
    return dict(course=x["course"],source=x["last"],first=x["first"]),hashed(p/"fit.json")


def collect():
    t=defaultdict(list)
    for j,r in enumerate(f.d.rhythms()):t["rhythms"].append(dict(j=j,visible="d"+"".join(map(str,r))))
    for n in f.d.PANELS:
        choices=f.d.old_cases(n)if n in f.d.EARLIER else f.d.fresh()
        for j,(x,y)in enumerate(choices):
            t["events"].append(dict(panel=n,j=j,first="p"+"_".join(map(str,x)),second="p"+"_".join(map(str,y))))
    for i in (1,2,3):
        for a in f.ARMS:
            if not (report.DATA/f.site(Path(),i,a,"original")/"repeat.json").exists():continue
            for method in f.COURSES:
                root=f.site(Path(),i,a,method)
                if not (report.DATA/root/"repeat.json").exists():continue
                x,y=[report.read(root/(k+".json"))for k in ("fit","repeat")]
                v=x["proof"]
                assert v==y["proof"]and v["code"]==f.code()and not y["log"]
                test,receipt=parent(i,a)
                tag=dict(seed=i,arm=a,objective=method)
                assert (test|tag).items()<=v.items()
                if method!="original":
                    for k,fn in (("weights","final.pt"),("checkpoint","early.pt")):
                        assert f.seal((report.DATA/root/fn).read_bytes())==v[k]
                    assert f.seal(bytes.fromhex("".join(u["data"] for u in x["log"])))==v["course"]
                    for q in x["log"]:t["learning"].append(dict(**tag,**q))
                else:assert not x["log"]
                t["fits"].append(dict(**tag,**test,parent=receipt,
                        **{k:v[k] for k in ("n","width","last","version","weights","checkpoint","resume")},
                        mac=MEASURES[a][2],scripts=f.seal(json.dumps(v["code"],sort_keys=True).encode()),
                        fit=hashed(root/"fit.json"),repeat=hashed(root/"repeat.json"),train=x["train"],
                        total=x["total"],again=y["total"]))
                for n in f.d.PANELS:
                    label=dict(**tag,panel=n)
                    s=v["observations"][n]
                    t["panels"].append(dict(**label,**{k:s[k]for k in ("data","trace","dynamics","loss")},
                                          ticks=s["steps"],seconds=x["times"][n],again=y["times"][n]))
                    for j,(w,b,u,g)in enumerate(s["marks"]):
                        t["turns"].append(dict(**label,j=j,good=w,first=b,gain=u,drop=g))
                    for j in range(0,len(s["answers"]),12):
                        t["groups"].append(dict(**label,j=j//12,answers=s["answers"][j:j+12]))
    assess(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        size=6000 if k in ("groups","turns") else 1600
        for j in range(0,len(rows),size):
            report.output("flysettler_%s_%03d.csv"%(k,1+j//size),rows[j:j+size])
    print("FLYSETTLER",len(t["fits"]),len(t["decisions"]))


if __name__=="__main__":emit()
