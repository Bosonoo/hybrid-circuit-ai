"""Export only numeric traces, predictions and dependency fingerprints."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import castlink_totals as totals
from castlink_totals import c
from twoends_scores import read,digest,HERE,ROOT


def study(t,i):
    base=ROOT/f"v2castlink{i}"
    if not all((base/a/"replay.json").is_file()for a in c.MODES):return
    course=c.practice(i)
    tasks=c.decks(i)
    all_counts={}
    for a in c.MODES:
        d=base/a
        x={k:read(d/(k+".json"))for k in ("pre","fit","exam","replay")}
        prior,fit,trial,repeated=(u["proof"]for u in x.values())
        plan=fit["plan"]
        assert trial==repeated and trial["arm"]==plan["arm"]==a and plan==prior["plan"]
        assert trial["seed"]==plan["seed"]==i and trial["source"]==digest(d/"fit.json")
        assert trial["model"]==fit["model"] and fit["saved"]==digest(d/"model.pt")
        assert fit["origin"]==digest(d/"pre.json") and prior["checkpoint"]==digest(d/"step100.pt")
        assert fit["trace"][:10]==prior["trace"][-10:]and fit["restarted"]==prior["restarted"]
        assert prior["probe"]==fit["probe"] and plan["course"]==c.stamp(course)
        assert plan["steps"]==c.STEPS==len(fit["trace"])+100 and len(prior["trace"])==110
        assert plan["initial"]==c.SALT+i and plan["lr"]==c.RATE and plan["clip"]==1.
        for name,sha in plan["sources"].items():
            assert digest(HERE/(name+".py"))==sha
        all_counts[a]=plan["params"]
        start=dict(seed=i,arm=a)
        t["fits"].append(dict(**start,params=plan["params"],state=plan["state"],ear=plan["ear"],
            init=plan["initial"],initial=plan["start"],data=plan["course"],version=plan["version"],
            code=c.stamp(plan["sources"]),step100=prior["checkpoint"],anchor=prior["anchor"],
            restored=fit["restarted"],source=fit["origin"],fit=trial["source"],final=fit["saved"],
            model=fit["model"],exam=digest(d/"exam.json"),replay=digest(d/"replay.json"),
            prototypes=trial.get("prototypes",""),serial=fit["probe"]["serial"],
            **{"s_"+k:v["elapsed"] for k,v in x.items()}))
        if a!="gru":
            assert len(fit["delay"])==6 and abs(sum(fit["delay"])-1)<1e-5
            t["lag"].append(dict(**start,**{f"distance{k+1}":v for k,v in enumerate(fit["delay"])}))
        for n,r in enumerate(prior["trace"][:100]+fit["trace"],1):
            t["updates"].append(dict(**start,n=n,loss=r[0],norm=r[1],people=r[2],tools=r[3],both=r[4]))
        assert len(trial["training"])==4096 and set(trial["panels"])==set(tasks)
        for j in range(0,4096,128):
            t["practice"].append(dict(**start,start=j,picks=totals.encode(trial["training"][j:j+128])))
        for p in c.PANELS:
            v=trial["panels"][p]
            assert v["hash"]==c.stamp(tasks[p])
            assert set(v["outputs"])==({"ordinary"}if a=="gru"else set(totals.OPERATIONS))
            check=v["check"]
            assert check["hidden"]==1 and max(check[m]for m in ("serial","causal","pad"))<.001
            t["checks"].append(dict(**start,panel=p,deck=v["hash"],scores=v["raw"],bank=v["bank"],
                        cue=v["cue"],**check))
            for label,y in v["outputs"].items():
                t["results"].append(dict(**start,panel=p,mode=label,picks=totals.encode(y)))
    assert all(all_counts[a]==9945 for a in c.MODES[:-1])and all_counts["gru"]==10089
    totals.score(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),1200):
            report.output("castlink_%s_%02d.csv"%(k,j//1200+1),v[j:j+1200])
    print("CASTLINK",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
