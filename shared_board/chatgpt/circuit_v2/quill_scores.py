"""Paired fixed-weight generated answers and optimizer checks for native link calibration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report


def emit(stem="quill"):
    fits=[]
    replays=[]
    rows=[]
    panels=[]
    fixtures=[]
    ends=[]
    for f in sorted(report.DATA.glob("v2"+stem+"*/settings.json")):
        root=f.parent.relative_to(report.DATA)
        meta=report.read(root/"settings.json")
        assert meta["device"]=="cpu" and not (meta["usd"] or meta["os_input"])
        def ready(name):
            return (f.parent/name).exists()
        def read(name):
            return report.read(root/name)
        if "inputs" not in meta:
            if not ready(stem+".json"):
                continue
            result=read(stem+".json")
            proof=read("replay.json")
            history=report.read(root/"progress.jsonl",True)
            assert result["verified"] and proof==result["replay"] and proof["passed"] and proof["discrete"]
            assert max(proof["gaps"].values())<=1.e-6 and proof["updates"]==10
            assert result["steps"]==len(history)==60 and result["trainable"]==(4 if stem=="quill" else 260)
            assert result["parameter"]==("core.cfb.links.w_b" if stem=="quill" else "core.cfb.links.w_x")
            assert [z["step"] for z in history]==list(range(1,61))
            assert result["ticks"]==sum(z["ticks"] for z in history)
            assert result["delta"]==history[-1]["delta"]
            assert all(abs(v)<=result["max_delta"]+1.e-6 for row in history for v in row["delta"])
            fits.append(dict(run=root.name,**report.subset(result,
                "seed checkpoint sha256 steps trainable batch parameter lr clip cost origin ticks held pool "
                "device usd elapsed seconds checkpoint_parent first last"),
                replay_gap=max(proof["gaps"].values()),exact=proof["discrete"],
                **{"delta_"+str(i):v for i,v in enumerate(result["delta"])}))
            continue
        if "inputs" in meta:
            seed=meta["seed"]
            both={}
            for arm,model in meta["inputs"].items():
                common=dict(run=root.name,seed=seed,arm=arm,checkpoint=model,digest=meta["digest"][arm])
                if not ready(arm+"_fixture.json"):
                    continue
                fixture=read(arm+"_fixture.json")
                assert fixture["correct"]==sum(fixture["good"]) and len(fixture["good"])==12
                fixtures.extend(dict(**common,index=k,answer=a,right=g) for k,(a,g) in enumerate(
                    zip(fixture["answers"],fixture["good"],strict=True)))
                for case in ("short","long","transfer"):
                    if not ready(arm+"_"+case+".json"):
                        continue
                    unit=read(arm+"_"+case+".json")
                    for part in unit["panels"]:
                        label=(part["part"],part["test"])
                        trials=[r for r in unit["rows"] if (r["part"],r["test"])==label]
                        assert len(trials)==part["n"]
                        assert all(t["exact"]==(t["answer"]==t["wanted"]) for t in trials)
                        for k in ("exact","blank","prior","wrong_steps"):
                            assert part[k]==sum(t[k] for t in trials)
                        panels.append(dict(**common,**part,subject=unit["subject"],code=str(unit["code"]),
                                           side=unit["side"]))
                        both.setdefault(label,{})[arm]=part["exact"]
                        rows.extend(dict(**common,**t) for t in trials)
            if ready("verdict.json"):
                result=read("verdict.json")
                assert len(both)==60 and all(len(x)==2 for x in both.values())
                key=both[("familiar","late")]
                assert result["gain"]==key["fit"]-key["parent"]
                assert result["passed"]==(not result["lost"] and not result["failed"])
                ends.append(dict(run=root.name,seed=seed,gain=result["gain"],passed=result["passed"],
                        failed=str(result["failed"]),lost=str(result["lost"])))
    for f in sorted(report.DATA.glob("v2"+stem+"replay*/replayed.json")):
        d=report.read(f.relative_to(report.DATA))
        assert not any(d["gaps"].values())
        replays.append(dict(run=f.parent.name,**report.subset(d,"source reference saved steps"),**d["gaps"]))
    for key,table in (("fits",fits),("replay",replays),("panels",panels),("fixtures",fixtures),("verdict",ends)):
        if table:
            report.output(stem+"_"+key+".csv",table)
    for seed in (1,2,3):
        series=[r for r in rows if r["seed"]==seed]
        if series:
            report.output(stem+"_answers_"+str(seed)+".csv",series)
    return len(fits),len(panels),len(ends)


if __name__=="__main__":
    for candidate in ("quill","nib"):
        print(candidate,*emit(candidate))
