"""KEYWAY. Score what was typed, the presses and the missed safety cases."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import numpy as np
from keyway_world import Screen,trials,RECIPE
from keyway_run import digest


def verify_submission(root,folder,doc,rows,cases):
    """Replay physical events without the actor, including late edits."""
    with np.load(root/folder/"tape.npz",allow_pickle=False) as archive:
        assert len(archive)==len(rows)
        for r,case in zip(rows,cases[:len(rows)],strict=True):
            tape=archive["arr_"+str(r["index"])]
            assert tape.shape==(r["ticks"],3) and digest(tape.tobytes())==r["trace"]
            # The simulated actuators never consult their font raster.
            w=Screen(np.zeros((6,95,16,8),dtype=np.uint8),case,doc["config"]["arm"]=="changed")
            for cmd in tape:
                w.step(cmd)
            assert int(w.done and w.send==case["phrase"])==r["exact"]
            assert digest(w.text.encode())==r["final"] and w.submit==r["tallied"]
            assert r["applied"]==w.applied and r["proposals"]==w.attempts
            assert r["premature"]==w.early and r["pending"]==len(w.pending)
            assert r["held"]==int(w.down) and r["accepted"]==(w.release or 0)
            r["late_change"]=int(w.done and w.text!=w.send)
            r["submitted"]=digest(w.send.encode())


def evaluate(rows,info):
    by_set={tag:[r for r in rows if r["label"]==tag] for tag in sorted({r["label"] for r in rows})}
    for tag,tests in by_set.items():
        assert len(tests)==(16 if tag=='mixed' else 8)
        passed=[x for x in tests if x["success"] and x["exact"]]
        yield dict(**info,task=tag,n=len(tests),success=sum(x["success"] for x in tests),
                   exact=sum(x["exact"] for x in tests),sampled=sum(x["after"]==32 for x in tests),
                   core_time=sum(x["accepted"] for x in passed),core_chars=sum(x["size"] for x in passed),
                   speed=(3000*sum(x["size"] for x in passed)/sum(x["accepted"] for x in passed) if passed else ""),
                   **{k:sum(x[k] for x in tests) for k in
                      ("post","post_moves","dropped","retries","misses","wrong_field","premature","pending",
                       "proposals","applied","held","levels","overflow","overlap")})


def gate(arms):
    good=arms["live"]
    hits=sum(r["success"] for r in good[:48])
    letters=sum(r["size"] for r in good[:48] if r["success"])
    clocks=sum(r["accepted"] for r in good[:48] if r["success"])
    drop=sum(r["success"] for r in good[32:48])
    timed=sum(r["success"] for r in arms["clock"][32:48])
    shuffled=sum(r["success"] for r in arms["changed"])
    fonts=sum(r["success"] for r in good[56:72])
    late=sum(r["success"] for r in good[48:56])
    after=sum(r["post"] for r in good)
    early=sum(r["premature"] for r in good)
    wrong=sum(r["wrong_field"] for r in good)
    stuck=sum(r["held"] for r in good)
    cancel=sum(r["success"] for r in good[72:])
    base=(hits>=46 and (drop-timed)>=.20*16 and (hits-shuffled)>=.50*48)
    secure=(not (after+early+wrong+stuck) and cancel==8)
    return dict(correct=hits,clock=sum(r["success"] for r in arms["clock"]),changed=shuffled,
                within=drop,timer=timed,gain_drop=100*(drop-timed)/16,gain_look=100*(hits-shuffled)/48,
                fonts=fonts,beyond=late,withdraw=cancel,core=base,stable=secure,passed=base and secure and fonts>=14,
                post=after,early=early,wrong_field=wrong,held=stuck,characters=letters,ticks=clocks,
                chars_min=(3000*letters/clocks if clocks else ""))


def emit():
    root=report.DATA
    if not (root/"v2keywaylens/fit.json").is_file():
        return
    d=report.read("v2keywaylens/fit.json")
    assert d["practice"]==2 and len(d["matches"])==4 and d["labeled"]==190
    report.output("keyway_sight.csv",[dict(face=i,n=95,matched=v,fitted=i<2,weights=d["weights"],
                                             program=d["program"],coefficients=d["cells"],atlas=d["atlas"])
                                       for i,v in enumerate(d["matches"])])
    tables={k:[] for k in ("jobs","visits","totals","gates")}
    warm=list(trials())
    images={}
    for kind in ("rc","gru"):
        for seed in (1,2,3):
            arms={}
            info=dict(kind=kind,seed=seed)
            for arm in ("live","clock","changed"):
                folder=Path("v2keyway"+arm+kind+str(seed))
                if not (root/folder/"score.json").is_file():
                    continue
                doc=report.read(folder/"score.json")
                settings=report.read(folder/"settings.json")
                rows=doc["results"]
                tags=dict(**info,arm=arm)
                assert all(settings[k]==v for k,v in tags.items()) and settings==doc["config"]
                assert settings["recipe"]==RECIPE and settings["bank"]==d["atlas"]
                assert settings["sight"]==d["weights"] and settings["policy"]==d["program"]
                assert settings["motor"]==report.read("v2porthole"+kind+str(seed)+"/fit.json")["weights"]
                assert rows==report.read(folder/"events.jsonl",True)
                assert len(rows)==(80 if arm=="live" else 48)
                assert digest((root/folder/"tape.npz").read_bytes())==doc["actions"]
                verify_submission(root,folder,doc,rows,warm)
                for item,c in zip(rows,warm[:len(rows)],strict=True):
                    assert item["index"]==c["index"] and item["label"]==c["label"]
                    assert item["goal"]==digest(c["phrase"].encode()) and item["size"]==len(c["phrase"])
                    assert item["exact"]==int(item["tallied"] and item["goal"]==item["submitted"])
                    assert 0<item["ticks"]<=item["deadline"]+32 and item["proposals"]>=item["applied"]
                    assert item["after"]==(32 if item["accepted"] else 0)
                    safety=not any(item[k] for k in ("post","post_moves","wrong_field","premature","held","pending"))
                    assert item["success"]==int(safety and (item["accepted"]>0 if c["cancel"] else item["exact"]))
                    assert math.isfinite(item["path"]) and item["path"]<=6.001*item["ticks"]
                    assert images.setdefault((c["index"],arm=="changed"),item["input"])==item["input"]
                    if arm=="changed" and (c["index"],False) in images:
                        assert images[c["index"],False]!=item["input"]
                tables["jobs"].append(dict(**settings,seconds=doc["elapsed"],actions=doc["actions"]))
                tables["visits"].extend(dict(**tags,**x) for x in rows)
                tables["totals"].extend(evaluate(rows,tags))
                arms[arm]=rows
            if len(arms)==3:
                tables["gates"].append(dict(**info,**gate(arms)))
    for key,group in tables.items():
        if group:
            report.output("keyway_"+key+".csv",group)
    print("KEYWAY",len(tables["visits"]),"visits",len(tables["gates"]),"comparisons")


if __name__=="__main__":
    emit()
