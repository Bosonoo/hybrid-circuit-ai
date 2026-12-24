"""FLYWORD repeatable evidence. Public release contains only hashes and indices."""
import sys,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyword_run as r
from flyword_run import seal
from flytale_scores import report,hashed
import test_flyword_public as test


def collect():
    assert test.PANELS==r.PANELS and test.ARMS==r.ARMS and test.FORMS==r.FORMS
    t=defaultdict(list)
    for i in (1,2,3):
        home=r.site(Path(),i)
        if not (report.DATA/home/"replay.json").is_file():continue
        x,z=[report.read(home/(k+".json"))for k in ("exam","replay")]
        proof=x["proof"]
        assert proof==z["proof"]and proof["code"]==r.script()and proof["seed"]==i
        rec=dict(seed=i,relay=proof["relay"],scripts=seal(json.dumps(proof["code"],sort_keys=True).encode()),
                   exam=hashed(home/"exam.json"),replay=hashed(home/"replay.json"),seconds=x["seconds"],again=z["seconds"])
        for a in test.ARMS:
            src=r.b.directory(Path(),i,a)/"replay.json"
            parent=report.read(src)["proof"]
            assert parent["relays"]["slots"]==rec["relay"]
            rec[a]=hashed(src)
            assert dict(**parent["readers"],source=rec[a])==proof["setup"][a]
            for k in test.READERS:
                rec[a+"_"+k]=parent["readers"][k]
                for n in test.PANELS:
                    values=proof["data"]["_".join((a,k,n))]
                    assert len(values)==4
                    for j,row in enumerate(values):
                        for u in test.FORMS:
                            obj=row[u]
                            assert len(obj["failures"])==8
                            for l,s in enumerate(obj["failures"]):
                                t["trials"].append(dict(seed=i,arm=a,reader=k,panel=n,form=u,j=j*8+l,
                                  **{f:obj[f]for f in ("seen","charge","levels","persons","empty")},**s,
                                  **{w:obj["out"][w]["values"][l]for w in r.d.WORDS}))
        t["runs"].append(rec)
    test.grade(t)
    return t


def emit():
    t=collect()
    for k,vals in t.items():
        for j in range(0,len(vals),700):report.output("flyword_%s_%03d.csv"%(k,j//700+1),vals[j:j+700])
    print("FLYWORD",len(t["runs"]),len(t["trials"]),len(t["decision"]))


if __name__=="__main__":emit()
