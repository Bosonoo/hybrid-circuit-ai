"""Check every benchmark and independent eager comparison before choosing a path."""
from collections import defaultdict
import statistics
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def choice(pairs):
    assert len(pairs)==3
    by_seed=[(statistics.mean(a),statistics.mean(b)) for a,b in pairs]
    base,test=(statistics.mean(x) for x in zip(*by_seed,strict=True))
    meets=all(b<=1.02*a for a,b in by_seed) and test<=.95*base
    return dict(original=base,captured=test,percent=100.*(1.-test/base),selected=meets,
                worst_regression=max(100*(b/a-1.) for a,b in by_seed))


def emit():
    timings=[]
    decisions=[]
    for evidence in sorted(report.DATA.glob("v2stag*/stage_done.json")):
        root=Path(evidence.parent.name)
        cfg=report.read(root/evidence.name)
        if cfg["setup_only"]:
            continue
        assert cfg["warm"]==64 and cfg["indices"]==[0,2] and cfg["small"]==1000 and cfg["large"]==3772
        assert cfg["usd"]==0. and not cfg["os_input"]
        rows=defaultdict(list)
        for seed in (1,2,3):
            group=root/f"trial{seed}"
            prev=report.read(group/"parent.json")
            large=Path(f"v2wallround{seed}")
            compact=Path(f"v2clockround{seed}")
            for earlier in compact,large:
                before=report.read(earlier/"settings.json")
                assert before["checkpoint"]==prev["checkpoint"] and before["digest"]==prev["sha256"]
                transfer=report.read(earlier/"transfer_check.json")
                assert transfer["ticks"]==10 and transfer["byte_equal"]
            assert all(q["passed"] for q in report.read(compact/"validation.json").values())
            wide=report.read(large/"wall_comparison.json")
            assert all(q["repeated"] and q["eager"]["passed"] for q in wide)
            for size in ("small","large"):
                setup=report.read(group/(size+"_setup.json"))
                assert setup["ticks"]==10 and setup["comparisons"]>10
                check=report.read(group/(size+"_audit.json"))
                assert check["ticks"]==cfg[size]+64 and check["bitwise"] and len(check["trials"])==4
                if size=="large":
                    assert check["observed"]["stories"]==[q["reference"] for q in wide]
                else:
                    assert len(check["observed"]["effects"])==8
                for j,tag in enumerate(check["trials"]):
                    trial=report.read(group/(tag+".json"))
                    leg=trial["arm"]
                    assert leg==("baseline","pinned","pinned","baseline")[j]
                    assert trial["pair"]==j//2 and trial["position"]==j%2
                    assert trial["observed"]==check["observed"] and trial["seed"]==seed
                    rows[size,seed,leg].append(trial["latency"]["host"]["p95"])
                    for scope,times in trial["latency"].items():
                        assert times["n"]==cfg[size] and times["median"]<=times["p95"]<=times["p99"]<=times["worst"]
                        timings.append(dict(run=root.name,seed=seed,sha256=prev["sha256"],size=size,arm=leg,
                            pair=j//2,position=j%2,clock=scope,wall=trial["elapsed"],**times,
                            checked_ticks=check["ticks"],comparisons=check["comparisons"],exact=check["bitwise"],
                            met=times["p95"]<=20 and times["p99"]<=40))
        for size in ("small","large"):
            pair=[(rows[size,i,"baseline"],rows[size,i,"pinned"]) for i in (1,2,3)]
            decisions.append(dict(run=root.name,size=size,**choice(pair)))
    if decisions:
        report.output("staging.csv",timings)
        report.output("staging_decision.csv",decisions)
        print(decisions)


if __name__=="__main__":
    emit()
