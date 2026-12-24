"""FLYTALER. Same controlled endpoints, public synthetic choices and count-only notes."""
from collections import defaultdict
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytaler_exam as e
from flytaler_exam import d,c,seal,train
from flytale_scores import report,hashed,compact
from test_flytaler_public import grade


def collect():
    t=defaultdict(list)
    for i in (1,2,3):
        for u in d.ARMS:
            for k in c.READERS:
                if u=="plain":continue
                path=train.site(Path(),i,k,u)
                if not(report.DATA/path/"repeat.json").is_file():continue
                a,b=[report.read(path/(q+".json"))for q in ("fit","repeat")]
                mark=dict(seed=i,reader=k,course=u)
                z=a["proof"]
                assert z==b["proof"]and z["code"]==train.code()and mark.items()<=z.items()
                for f,file in (("cut","cut.pt"),("weights","final.pt")):
                    assert seal((report.DATA/path/file).read_bytes())==z[f]
                assert seal(json.dumps(a["trace"],sort_keys=True).encode())==z["rows"]
                t["fits"].append(dict(**{n:v for n,v in z.items()if n!="code"},
                      scripts=seal(json.dumps(z["code"],sort_keys=True).encode()),checked=b["checked"],
                      fit=hashed(path/"fit.json"),repeat=hashed(path/"repeat.json"),
                      seconds=a["seconds"],again=b["seconds"]))
                for v in a["trace"]:t["learning"].append(dict(**mark,**v))
            for holder in c.OWN:
                path=e.site(Path(),i,holder,u)
                if not(report.DATA/path/"replay.json").is_file():continue
                a,b=[report.read(path/(q+".json"))for q in ("exam","replay")]
                z=a["proof"]
                mark=dict(seed=i,arm=holder,course=u)
                assert z==b["proof"]and z["code"]==e.code()and mark.items()<=z.items()
                ref=e.old.site(Path(),i,holder)/"replay.json"
                parent=report.read(ref)["proof"]
                assert hashed(ref)==z["source"]and parent["relay"]==z["relay"]
                t["runs"].append(dict(**mark,**z["readers"],source=z["source"],relay=z["relay"],
                    scripts=seal(json.dumps(z["code"],sort_keys=True).encode()),
                    exam=hashed(path/"exam.json"),replay=hashed(path/"replay.json"),
                    seconds=a["seconds"],again=b["seconds"]))
                sections=d.FRESH if u=="plain"else d.PANEL
                assert len(z["views"])==len(sections)*len(e.MODES)
                for n in sections:
                    for m in e.MODES:
                        name=n+"_"+m
                        label=dict(**mark,panel=n,mode=m)
                        for j,v in enumerate(z["views"][name]):
                            if n not in d.FRESH:
                                assert all(parent["views"][name][j][f]==v[f]for f in ("seen","judge","events","length"))
                            tag=dict(**label,j=j)
                            t["blocks"].append(dict(**tag,**{k:v[k]for k in
                              ("length","events","seen","judge","reader","levels","states","answers")},
                              result=seal(json.dumps(v["data"],sort_keys=True).encode())))
                            assert bool(v["resume"])==(j==0 and n==("fresh"if u=="plain"else"contrast"))
                            if v["resume"]:
                                assert seal((report.DATA/path/(m+".npy")).read_bytes())==v["resume"]["file"]
                                t["restore"].append(dict(**tag,**v["resume"]))
                            compact(t,label,v,j)
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        n=3000 if k=="groups"else 1080
        for j in range(0,len(rows),n):
            report.output("flytaler_%s_%03d.csv"%(k,1+j//n),rows[j:j+n])
    print("FLYTALER",len(t["fits"]),len(t["runs"]),t["effects"])


if __name__=="__main__":emit()
