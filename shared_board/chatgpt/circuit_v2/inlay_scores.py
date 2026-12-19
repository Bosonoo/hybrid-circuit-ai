"""Verify the complete paired deck and separate free from forced outcomes."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from inlay_cases import TICKS,FAMILIES,marker,answer


def score(name):
    d=report.read(name)
    tag=d["run"]
    assert name.name==f"inlay_{tag}.json" and d["suite"]==marker()
    assert not d["updates"] and not d["actuated"] and d["injected"] and list(TICKS)==d["clock"]
    source=report.read(name.with_name(tag+".json"))
    assert source["progress"][-1]["sha256"]==d["weights"]
    assert source["plan"]["config"]["kind"]==d["model"]
    bank=d["model"] in ("rivet","drain","bind","pool")
    arms=["intact","bank"] if bank else ["intact"]
    rows=d["rows"]
    index={(r["depth"],r["arm"],r["mode"],r["i"],r["j"],r["role"]):r for r in rows}
    assert len(index)==len(rows)==len(arms)*len(TICKS)*len(FAMILIES)*8
    details=[]
    totals=[]
    for depth in TICKS:
        for arm in arms:
            for mode in ("tell","follow"):
                groups=[]
                for i,(_,_,one,two) in enumerate(FAMILIES):
                    got=donor=pref=back=stopped=restored=0
                    gap=0.
                    for side in (0,1):
                        for role in (0,1):
                            r=index[depth,arm,mode,i,side,role]
                            stop=r["reason"]
                            assert stop in ("limit","end","control") and 0<=r["n"]<=12
                            assert r["restarted"]==(depth==TICKS[-1] and arm=="intact" and role==0)
                            assert all(math.isfinite(a) and a<=0 for a in r["score"])
                            right=side^role
                            got+=answer(r["text"],stop,mode,(one,two)[right])
                            donor+=answer(r["text"],stop,mode,(one,two)[1-right])
                            diff=r["score"][right]-r["score"][1-right]
                            gap+=diff
                            pref+=diff>1.e-6
                            back+=diff< -1.e-6
                            stopped+=stop=="end"
                            restored+=r["restarted"]
                    assert got+donor<=4
                    one_group=dict(run=tag,depth=depth,arm=arm,mode=mode,item=i,fresh=int(i>=8),
                            correct=got,donor=donor,all_right=int(got==4),all_donor=int(donor==4),
                            forced=pref,prefer=int(pref==4),reversed=int(back==4),mean_margin=gap/4,
                            ended=stopped,restored=restored)
                    groups.append(one_group)
                    details.append(one_group)
                stats={k:sum(g[k] for g in groups) for k in ("correct","donor","all_right","all_donor",
                                      "forced","prefer","reversed","ended","restored")}
                totals.append(dict(run=tag,depth=depth,arm=arm,mode=mode,n=64,**stats,
                          ordinary=sum(g["correct"] for g in groups[:8]),novel=sum(g["correct"] for g in groups[8:]),
                          mean_margin=sum(g["mean_margin"] for g in groups)/16,
                          seconds=d["seconds"],weights=d["weights"]))
    return details,totals


def emit():
    by_path=sorted(report.DATA.glob("v2workspace*/inlay_*.json"))
    if not by_path:
        return
    trials=[]
    panel=[]
    for p in by_path:
        a,b=score(p.relative_to(report.DATA))
        trials.extend(a)
        panel.extend(b)
    assert len(set(v["run"] for v in panel))==len(by_path)
    report.output("books_inlay.csv",panel)
    for i in ("1","2","3"):
        subset=[t for t in trials if t["run"].endswith(i)]
        if subset:
            report.output(f"inlay_pairs{i}.csv",subset)
    print("verified",len(by_path),"fits",len(trials),"quartets")


if __name__=="__main__":
    emit()
