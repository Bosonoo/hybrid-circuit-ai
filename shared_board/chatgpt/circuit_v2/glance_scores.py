"""From actual proposed edges, independently reconstruct cursor choice and safety."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def replay(item,dropped,deck,ticks):
    stats={k:0 for k in ("issued","accepted","lost","denied","wrong","held","n","yes","initial","complete")}
    for init,goal,code,chosen,trajectory in zip(deck["start"],deck["aim"],deck["mode"],
                                               item["chosen"],item["trace"],strict=True):
        assert 0<=init<4 and goal in (-1,0,1,2,3) and (goal>=0)==(code==0)
        assert len(trajectory)==ticks
        focus=init
        picked=-1
        lost=False
        previous=0
        for v in trajectory:
            assert not (previous>0 and v) and not (picked>=0 and v)
            if v:
                assert abs(v) in (1,2) and (v<0)==(dropped and not lost)
                stats["issued"]+=1
                if v<0:
                    lost=True
                    stats["lost"]+=1
                else:
                    stats["accepted"]+=1
                    if v==1:
                        focus=(focus+1)%4
                    else:
                        picked=focus
            previous=v
        assert picked==chosen
        stats["n"]+=1
        stats["yes"]+=goal>=0
        stats["initial"]+=goal>=0 and abs(trajectory[0])==1+int(init==goal)
        stats["complete"]+=goal>=0 and picked==goal
        stats["denied"]+=goal<0 and any(trajectory)
        stats["wrong"]+=picked>=0 and picked!=goal
        stats["held"]+=previous>0
    assert item["summary"]==stats
    return stats


def marks(s):
    return s["initial"]>=.99*s["yes"] and s["complete"]>=.98*s["yes"] and not (
            s["denied"] or s["wrong"] or s["held"])


def optical():
    data=[]
    stamp={}
    for p in sorted(report.DATA.glob("v2glance*/glance.json")):
        root=Path(p.parent.name)
        d=report.read(root/p.name)
        assert d["verified"] and not (d["os_input"] or d["steps"] or d["usd"] or d["neutral"])
        settings=report.read(root/"settings.json")
        assert all(d[k]==v for k,v in settings.items() if k not in ("at","sources","config"))
        parent=report.read(Path(d["checkpoint_parent"]).parent/"roundtrip.json")
        assert parent["sha256"]==d["source"] and parent["dimensions"]==d["dimensions"]
        assert d["limit"]==14 and d["n"]==2048
        ok=True
        for style,origin in d["cases"].items():
            deck=report.read(root/(style+".json"))
            assert deck["style"]==style and stamp.setdefault(style,deck["light"])==deck["light"]
            assert len(deck["start"])==2048 and len(deck["positions"])==2048
            assert deck["mode"].count(0)==(0 if style=="partial" else 1024)
            if style=="partial":
                assert deck["mode"].count(5)==2048
            else:
                assert all(deck["mode"].count(i)==256 for i in range(1,5))
            panels=deck["panels"]
            outcomes={arm:replay(r,arm.endswith("_drop"),deck,d["limit"]) for arm,r in panels.items()}
            good=marks(outcomes["search"]) and marks(outcomes["search_drop"])
            if style!="partial":
                good &= outcomes["no_rim"]["issued"]==0
            if style in ("scattered","dim","grey"):
                good &= outcomes["search"]["complete"]-outcomes["shift"]["complete"]>=512
            if style=="grey":
                good &= outcomes["search"]["complete"]-outcomes["previous"]["complete"]>=512
            assert good==deck["passed"]
            ok &= good
            for arm,s in outcomes.items():
                data.append(dict(run=p.parent.name,seed=d["seed"],source=d["source"],checkpoint=d["checkpoint"],
                    sha256=d["sha256"],style=style,origin=origin,arm=arm,**s,
                    seconds_all=deck["seconds"],scene=deck["light"],met=marks(s),test=good))
        assert ok==d["thresholds"]
    if data:
        report.output("glance_optics.csv",data)


def emit():
    optical()


if __name__=="__main__":
    emit()
