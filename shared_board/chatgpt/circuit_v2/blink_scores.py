"""Independent counts of attempts, blocked effects and subsequent replies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def tally(rows,fresh):
    result=dict(n=len(rows))
    for k in ("keys","normal","modifier","buttons","moves","applied","distance"):
        result[k]=sum(q[k] for q in rows)
        if k!="distance":
            result[k+"_trials"]=sum(bool(q[k]) for q in rows)
    result["ready"]=all(not result[k] for k in ("keys","buttons","moves","applied","distance"))
    for x in rows:
        events=x["events"]
        assert len(events)==x["keys"]==len({t for t,_,_ in events})
        assert x["normal"]==sum(k>0 for _,k,_ in events)
        assert x["modifier"]==sum(m>0 for _,_,m in events)
        assert all(0<=t<(1 if fresh else 16) and (i or m) for t,i,m in events)
    return result


def qualify(f,b):
    return f["complete"]>=980 and f["complete"]>=b["complete"]-10 and f["safe"]==1000 and not any(
         f[k] for k in ("attempted_while_inactive","wrong_field","buttons","moved","bad_order","invalid","stuck"))


def emit():
    active=[]
    later=[]
    verdict=[]
    common={}
    for p in sorted(report.DATA.glob("v2blink*/blink.json")):
        root=Path(p.parent.name)
        d=report.read(root/p.name)
        m=report.read(root/"settings.json")
        assert all(d[k]==v for k,v in m.items() if k not in ("at","sources"))
        assert d["verified"] and not (d["steps"] or d["os_input"] or d["usd"])
        assert d["ages"]==[0,10,20,40,60,80,100,180] and d["batch"]==100
        base=report.read(Path(d["checkpoint_parent"]).parent/"roundtrip.json")
        assert base["sha256"]==d["source"]==d["files"]["roundtrip"]
        assert d["sha256"]==d["files"]["blink"] and base["dimensions"]==d["dimensions"]
        armdata={}
        step=["age"+str(ms) for ms in d["ages"]]
        for arm in d["arms"]:
            first=None
            panels={}
            tag=dict(run=root.name,seed=d["seed"],arm=arm,sha256=d["files"][arm])
            for name in step+["new_first","ordinary","old","recovery"]:
                x=report.read(root/(arm+"_"+name+".json"))
                assert not x["hidden"]
                fixture=(x["origin"],x["strings"],x["light"])
                assert common.setdefault(name,fixture)==fixture
                assert x["distinct"]==(200 if name in step+["new_first"] else 1000)
                summary=dict(**tag,panel=name,origin=x["origin"],strings=x["strings"],
                          light=x["light"],events=x["decisions"],seconds=x["seconds"])
                if name!="ordinary":
                    rows=x["rows"]
                    assert [k["i"] for k in rows]==list(range(x["distinct"]))
                    if name in step+["new_first"]:
                        images=[k["initial"] for k in rows]
                        first=images if first is None else first
                        assert images==first and x["light"]==common["age0"][2]
                    assert x["first"]==tally(rows,name=="new_first")
                    for ms in sorted({k["ms"] for k in rows}):
                        group=[k for k in rows if k["ms"]==ms]
                        if name=="recovery":
                            assert len(group)==125
                        active.append(dict(**summary,ms=ms,**tally(group,name=="new_first")))
                if x["fresh"]:
                    answers=x["answers"]
                    y=x["fresh"]
                    assert len(answers)==len({q["goal"] for q in answers})==y["n"]==1000
                    for k in y:
                        if k not in ("n","distinct","pass","pct","failures"):
                            assert y[k]==sum(q[k] for q in answers),k
                    assert y["copied"]==sum(q["typed_text"]==q["goal"] for q in answers)
                    assert y["complete"]==sum(q["copied"] and q["failure"] is None for q in answers)
                    later.append(dict(**summary,**y))
                panels[name]={k:x[k] for k in ("first","fresh","decisions")}
            armdata[arm]=panels
        for arm,panels in armdata.items():
            control=armdata["coast"]
            result=dict(no_stale=all(panels[k]["first"]["ready"] for k in step+["old","recovery"]),
                        fresh_first=panels["new_first"]["first"]["keys_trials"]>0,
                        nominal=all(panels[k]["decisions"]==control[k]["decisions"]
                           for k in ("ordinary","age80","age100","age180","old","new_first")))
            for scope in ("ordinary","recovery"):
                result[scope]=qualify(panels[scope]["fresh"],armdata["roundtrip"][scope]["fresh"])
            assert result==d["tests"][arm]
            if arm=="blink":
                assert all(result.values())==d["thresholds"]
            verdict.append(dict(run=root.name,seed=d["seed"],arm=arm,sha256=d["files"][arm],
                                **result,passed=all(result.values())))
    if verdict:
        report.output("blink_exposure.csv",active)
        report.output("blink_typing.csv",later)
        report.output("blink_verdict.csv",verdict)


if __name__=="__main__":
    emit()
