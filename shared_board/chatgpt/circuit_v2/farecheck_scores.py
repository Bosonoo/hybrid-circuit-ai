"""FARECHECK. Retain all proof hashes and regrade the crossed interventions."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import farecheck_run as a
from farecheck_run import s,c,g,parent
from education_scores import has,indexed


def emit():
    data = defaultdict(list)
    for i in (1,2,3):
        for f in s.FAMILIES:
            root = a.site(Path(),i,f)
            if not has(root/"exam.json"): continue
            early,ref = indexed(root/"exam.json")
            cfg = early["config"]
            old,origin = indexed(parent.site(Path(),i,f,"feedback")/"repeat.json")
            assert cfg["previous"]==origin and cfg["fixed"]==old["proof"]["model"]
            assert cfg["seed"]==i and cfg["learner"]==f
            assert all(g.sha(Path(__file__).with_name(k+".py"))==d for k,d in cfg["code"].items())
            fit = dict(learner=f,seed=i,old=cfg["old"],new=cfg["new"],previous=origin,
                       config=c.seal(cfg),receipt=ref,repeat="pending",checked=0,seconds=early["seconds"],recheck=-1.)
            if has(root/"repeat.json"):
                again,other = indexed(root/"repeat.json")
                assert again["proof"]==early["proof"] and again["config"]==cfg
                fit.update(repeat=other,checked=1,recheck=again["seconds"])
                for mode in s.TYPES:
                    prior = {(v["branch"],v["leg"]):v for v in old["proof"]["tests"][mode]["answers"]}
                    for deck in s.DECKS:
                        records = early["proof"][mode][deck]
                        grading = defaultdict(list)
                        s.recount(grading,deck,records,dict(mode=mode),prior)
                        for k,vals in grading.items():
                            for obj in (early,again):
                                assert vals==[v for v in obj["checks"][k] if v["mode"]==mode and v["deck"]==deck]
                        data["paths"].extend(dict(learner=f,seed=i,mode=mode,deck=deck,**row) for row in records)
            data["fits"].append(fit)
    s.check(data)
    for k,rows in data.items():
        size = 90 if k=="paths" else 2500
        for j in range(0,len(rows),size):
            report.output(f"farecheck_{k}_{1+j//size:03d}.csv",rows[j:j+size])
    print("FARECHECK",len(data["fits"]),len(data["decisions"]))
