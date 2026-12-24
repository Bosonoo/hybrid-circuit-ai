"""PORTVOICE. Export only safe identification and numerical outcomes."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portvoice_run as r
from portvoice_run import w,ref,hp,staged
from test_portvoice_public import grade,ARMS
import report

H=report.DATA


def digest(x):return report.FILES[x.as_posix()]


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not (H/p/"replay.json").is_file():continue
        x,y=[report.read(p/(k+".json"))for k in ("exam","replay")]
        v=x["proof"]
        assert v==y["proof"]and v["scripts"]==r.scripts()and i==v["seed"]
        for a,site in (("trial",hp.site(Path(),i)/"off"),("speech",ref.root(Path(),i)),("models",staged.site(Path(),i))):
            for name in ("fit","repeat")if a=="models"else ("exam","replay"):
                doc=site/(name+".json")
                report.read(doc)
                assert digest(doc)==v["sources"][a+"_"+name]
        t["runs"].append(dict(seed=i,policy=v["policy"],scripts=w.stamp(v["scripts"]),
            atlas=v["atlas"],exam=digest(p/"exam.json"),replay=digest(p/"replay.json"),
            seconds=x["seconds"],again=y["seconds"],**v["sources"],**v["hashes"]))
        for d,side in enumerate(("prior","new")):
            for n,k in enumerate(sorted(v["examples"])):
                rows=v["examples"][k]
                for j in range(8):
                    q=rows[str(8*d+j)]
                    scores=q["volts"]
                    choices={}
                    if scores:
                        assert set(scores)==set(ARMS)
                        for a in ARMS:
                            s=scores[a]
                            assert len(s)==3 and min(s)>=0 and abs(sum(s)-1)<1.e-6
                            choices[a]=max(range(3),key=s.__getitem__)
                    else:choices={a:-1 for a in ARMS}
                    t["cases"].append(dict(seed=i,deck=side,j=8*n+j,situation=n,id=j,task=q["name"],
                        want=q["label"],**{a:q[a]for a in ("frame","input","ordered","heard","contacts","old","matched")},
                        **choices))
    grade(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        report.output("portvoice_%s_001.csv"%k,v)
    print("PORTVOICE",len(t["runs"]),len(t["cases"]))


if __name__=="__main__":emit()
