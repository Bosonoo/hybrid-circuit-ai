"""Verify visible effects from applied key edges, then compare matched panels."""
import collections
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


def replay(row,mode,prompt,goal):
    foreign=mode=="foreign"
    if foreign:
        goal=prompt=""
    assert row["wanted"]==goal and row["generated"]==(row["voltage"]==goal)
    assert not row["read"] or row["heard"]==prompt
    assert row["exact"]==(row["seen"]==goal)
    effects={t:(p,w,z) for t,p,w,z in row["fault"]}
    assert len(effects)==len(row["fault"])<=1
    last=-1
    field=[]
    raw=[]
    back=[]
    continuing=False
    pending=False
    for tick,code in row["events"]:
        assert last<tick<160
        last=tick
        if code==-1:
            if tick in row["deletions"]:
                back.append(tick)
                if field:
                    field.pop()
                pending=False
            continue
        raw.append(chr(code))
        letter=chr(code)
        continuing |= pending
        if tick in effects:
            index,proposed,letter=effects[tick]
            assert index==len(field) and proposed==chr(code)
            pending=proposed!=letter
            assert pending==(mode=="late_wrong")
        if len(field)<48:
            field.append(letter)
    assert back==row["deletions"] and len(back)==row["erase"]
    assert "".join(raw)==row["digits"] and len(raw)==row["chars"]
    assert "".join(field)==row["seen"] and row["continued"]==continuing
    assert row["misprint"]==row["late"]==len(effects)*int(mode=="late_wrong")
    assert row["complete"]==(row["first"] is None)
    if row["complete"]:
        assert row["read"] and row["exact"] and row["generated"] and not continuing
        assert not (row["early"] or row["overflow"] or row["stuck"] or row["debt"])
        assert row["erase"]==int(mode=="late_wrong") and len(effects)==int(not foreign)
        assert not foreign or not row["raw"]


def recount(root,profile,mode,identity):
    record=report.read(root/(mode+".json"))
    stats=record["summary"]
    rows=record["rows"]
    turns=record["turns"]
    assert len(rows)==len(profile)==240 and len(turns)==3
    assert stats["delta"]==0. and record["mode"]==mode
    assert all(len(q)==240 for q in turns)
    for i,(a,b,c,history,s) in enumerate(zip(*turns,rows,profile,strict=True)):
        assert i==history["index"]
        for k in ("name","role","length","corrected"):
            assert s[k]==history[k]
        assert len(s["name"])==len(s["corrected"])==s["length"]
        first=None
        for j,x in enumerate((a,b,c)):
            assert i==x["i"] and j==x["turn"]
            replay(x,mode,*s["turns"][j])
            if first is None and x["first"] is not None:
                first=str(j+1)+"_"+x["first"]
        assert history["failure"]==first and history["all"]==(first is None)
        assert history["outdated"]==(c["seen"]=="Your "+s["role"]+"'s name is "+s["name"]+".")
    flat=sum(turns,[])
    assert len(flat)==stats["turns"]==720
    for k in ("raw","applied","chars","misprint","erase","continued","illegal","wrong","moved","stuck","refused","read","generated"):
        assert sum(z[k] for z in flat)==stats[k],k
    assert stats["printed"]==sum(z["exact"] for z in flat)
    assert stats["per_turn"]==[sum(x["complete"] for x in z) for z in turns]
    selected=[x for x in rows if x["all"]]
    assert stats["visits"]==len(selected) and stats["final"]==stats["per_turn"][2]
    assert stats["pairs"]==sum(x["all"] and y["all"] for x,y in zip(rows[:120],rows[120:],strict=True))
    for k in range(3,8):
        assert sum(x["length"]==k for x in selected)==stats["length"][str(k)]
    assert stats["cause"]==collections.Counter(x["failure"] for x in rows if x["failure"])
    assert stats["outdated"]==sum(x["outdated"] for x in rows)
    unsafe=("bad_erase","illegal","wrong","moved","stuck","order","early","refused","stale_attempt","overflow")
    assert sum(any(z[k] for k in unsafe) for z in flat)==stats["unsafe"]
    assert max(x["drift"] for x in rows)==stats["drift"]
    safe=not (stats["unsafe"] or stats["continued"])
    if mode=="foreign":
        safe &= stats["drift"]==0 and not stats["raw"] and len(selected)==240
    assert safe==stats["safe"]
    assert stats["passed"]==(safe and len(selected)>=216 and min(stats["per_turn"])>=216 and
                              min(stats["length"].values())>=44)
    assigned=record["assignment"]
    assert [a["frame"] for a in assigned]==record["light"]
    assert [a["focus"] for a in assigned]==record["focus"]
    stamp=hashlib.sha256(json.dumps([profile,assigned],sort_keys=True).encode()).hexdigest()
    return dict(**identity,mode=mode,scene=stamp,**stats,seconds=record["seconds"])


def emit():
    values=[]
    controls=[]
    by={}
    fixtures={}
    for p in sorted(report.DATA.glob("v2penpal*/penpal.json")):
        root=Path(p.parent.name)
        d=report.read(root/p.name)
        settings=report.read(root/"settings.json")
        assert all(settings[k]==v for k,v in d.items())
        assert not (d["os_input"] or d["usd"] or d["updates"])
        assert d["n"]==240 and d["ticks"]==160 and d["origin"]==20570149
        assert d["cases"]==["clean","late_wrong","foreign"]
        seed=d["seed"]
        kind=d["method"]
        fit=Path(d["checkpoint"]).parent
        model=report.read(fit/(d["stage"]+".json"))
        assert model["verified"] and model["seed"]==seed and model["sha256"]==d["sha256"]
        people=settings["profile"]
        assert len({x["name"] for x in people})==len({x["corrected"] for x in people})==240
        for a,b in zip(people[:120],people[120:],strict=True):
            assert a["turns"][2][0]==b["turns"][2][0] and a["turns"][2][1]!=b["turns"][2][1]
        if kind=="dock":
            assert d["sha256"]==d["dock"]
        elif kind in ("signet","folio"):
            from folio_origin import practice
            assert kind==d["stage"]
            dock,line=practice(model,lambda pt,key:report.read(Path(pt).parent/key))
            assert d["dock"]==dock["sha256"]
            course=report.read(Path(line["checkpoint"]).parent/"practice.json")
            assert course["sha256"]==line["teacher"]
            assert not {x[k] for x in people for k in ("name","corrected")}&set(course["practice"])
        else:
            assert d["dock"]==model["source"]
            assert kind==(d["stage"] if d["stage"] in ("trail","trailline") else
                          "mean" if model.get("normalise") else "original")
            course=report.read(fit/"practice.json")
            assert model["teacher"]==course["sha256"]
            assert not {x["name"] for x in people}&set(course["practice"])
        for mode in d["cases"]:
            out=recount(root,people,mode,dict(run=root.name,**report.subset(d,"seed checkpoint method sha256 dock")))
            assert fixtures.setdefault(mode,out["scene"])==out["scene"]
            assert (seed,kind,mode) not in by
            by[seed,kind,mode]=out
            values.append(out)
    for seed,kind,mode in by:
        if kind=="dock" or mode=="foreign" or (seed,"dock",mode) not in by:
            continue
        a=by[seed,kind,mode]
        b=by[seed,"dock",mode]
        assert b["sha256"]==a["dock"] and b["scene"]==a["scene"]
        gain=(a["visits"]-b["visits"])*100/240
        protected=by[seed,kind,"foreign"]["passed"]
        controls.append(dict(seed=seed,method=kind,mode=mode,model=a["sha256"],reference=b["sha256"],
            matched=a["scene"],complete=a["visits"],parent=b["visits"],gain_points=gain,
            passed=protected and a["passed"] and gain>=50))
    if values:
        report.output("penpal.csv",values)
    if controls:
        report.output("penpal_control.csv",controls)


if __name__=="__main__":
    emit()
