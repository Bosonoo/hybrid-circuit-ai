"""Verify visible effects from applied key edges, then compare matched panels."""
import collections
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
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


def transfer(record):
    """Whole visible answers and physical disagreements, including overflow."""
    rows=[r for turn in record["turns"] for r in turn]
    differing=[r for r in rows if r["voltage"]!=r["seen"]]
    altered=sum(r["voltage"].lower()==r["seen"].lower() for r in differing)
    return dict(n=len(rows),same=len(rows)-len(differing),case_only=altered,
           other=len(differing)-altered,generated=sum(r["generated"] for r in rows),
           printed=sum(r["exact"] for r in rows),
           final_generation=sum(r["generated"] for r in record["turns"][-1]),
           delivered=sum(r["exact"] for r in record["turns"][-1]))


def audit_cases(by):
    from folio_origin import calibrated,restored
    def read(pt,key):
        return report.read(Path(pt).parent/key)
    fits=[]
    comparisons=[]
    for path in sorted(report.DATA.glob("v2case[123]/case.json")):
        fit=report.read(path.relative_to(report.DATA))
        base=calibrated(fit,read)
        restored(base,read)
        s=fit["seed"]
        assert fit["first"]["n"]==fit["last"]["n"]==4096 and fit["exemplars"]>0
        assert fit["history"][0]["step"]==1 and fit["history"][-1]["step"]==256
        lines=read(fit["checkpoint"],"fixture.json")
        assert len(lines)==12
        assert fit["legacy"]==sum(x["said"]==x["wanted"] for x in lines)
        assert fit["lost"]==sum(x["loss"] for x in lines)
        common=dict(run=path.parent.name,seed=s,sha256=fit["sha256"])
        fits.append(dict(**common,**report.subset(fit,"exemplars seconds total_seconds source origin exposure "
                  "updates batch legacy lost replay restore_gap eligible"),**fit["check"],
                  **{"before_"+k:v for k,v in fit["first"].items()},
                  **{"after_"+k:v for k,v in fit["last"].items()}))
        for mode in ("clean","late_wrong","foreign"):
            action=by.get((s,"case",mode))
            parent=by.get((s,"relink",mode))
            if not action or not parent:
                continue
            assert action["scene"]==parent["scene"]
            assert action["sha256"]==fit["sha256"] and parent["sha256"]==base["sha256"]
            a=transfer(report.read(Path(action["run"])/(mode+".json")))
            b=transfer(report.read(Path(parent["run"])/(mode+".json")))
            assert a["n"]==b["n"]==720
            no_drop=a["generated"]>=b["generated"]-.02*a["n"]
            clean=action["safe"] and action["stuck"]==0 and action["unsafe"]==0
            comparisons.append(dict(**common,mode=mode,source=base["sha256"],**a,
                 **{"parent_"+k:v for k,v in b.items()},drop=b["generated"]-a["generated"],
                 primary=a["same"]==720 and clean and no_drop and fit["lost"]==0,
                 secondary=a["same"]>=.99*720 and clean and no_drop and fit["lost"]==0,
                 early=parent["visits"],late=action["visits"],visits_pass=action["passed"]))
    if fits:
        report.output("case_train.csv",fits)
    if comparisons:
        report.output("case_transfer.csv",comparisons)


def audit_salute(by):
    from folio_origin import addressed,calibrated,restored,practice
    def read(pt,key):
        return report.read(Path(pt).parent/key)
    fits=[]
    comparisons=[]
    for path in sorted(report.DATA.glob("v2salute[123]/salute.json")):
        fit=report.read(path.relative_to(report.DATA))
        base=addressed(fit,read)
        origin=restored(calibrated(base,read),read)
        _,line=practice(origin,read)
        assert fit["labels"]==line["teacher"]
        seed=fit["seed"]
        before=read(base["checkpoint"],"fixture.json")
        after=read(fit["checkpoint"],"fixture.json")
        assert len(before)==len(after)==12
        assert all(x["wanted"]==y["wanted"] and x["said"]==y["parent"] for x,y in zip(before,after,strict=True))
        assert fit["lost"]==sum(r["loss"] for r in after)
        assert fit["legacy"]==sum(r["said"]==r["wanted"] for r in after)
        identity=dict(seed=seed,run=path.parent.name,sha256=fit["sha256"],source=base["sha256"])
        fits.append(dict(**identity,**report.subset(fit,"seconds total_seconds added solves histories legacy lost labels"),
                     **fit["check"],minimum=min(r["minimum"] for r in fit["fit"]),
                     **{k:sum(r[k] for r in fit["fit"]) for k in ("n","correct","support")}))
        for mode in ("clean","late_wrong","foreign"):
            both=[by.get((seed,m,mode)) for m in ("salute","case")]
            if not all(both):
                continue
            a,b=both
            assert (a["sha256"],b["sha256"])==(fit["sha256"],base["sha256"])
            assert a["scene"]==b["scene"]
            source,trial=[report.read(Path(entry["run"])/(mode+".json")) for entry in (b,a)]
            def miss(z):
                return sum(not r["generated"] for turn in z["turns"][:2] for r in turn)
            row=dict(**identity,mode=mode,scene=a["scene"],prior=miss(source),miss=miss(trial),
                     prior_whole=b["visits"],whole=a["visits"],final=a["final"],unsafe=a["unsafe"],
                     safe=a["safe"],no_increase=miss(trial)<=miss(source),legacy=fit["legacy"],
                     one_fit=a["passed"] and a["final"]>=238 and fit["legacy"]==12 and fit["lost"]==0)
            comparisons.append(row)
    if fits:
        report.output("salute_train.csv",fits)
    if comparisons:
        report.output("salute_delivery.csv",comparisons)
    all_modes=[]
    for mode in ("clean","late_wrong","foreign"):
        group=[r for r in comparisons if r["mode"]==mode]
        if len(group)==3:
            assert {r["seed"] for r in group}=={1,2,3}
            before=sum(r["prior"] for r in group)
            after=sum(r["miss"] for r in group)
            safe=all(r["one_fit"] and r["no_increase"] for r in group)
            success=(mode=="foreign" or (before>0 and 2*after<=before)) and safe
            all_modes.append(dict(mode=mode,prior=before,miss=after,passed=success))
    if all_modes:
        report.output("salute_transfer.csv",all_modes)


def emit():
    values=[]
    controls=[]
    by={}
    fixtures={}
    compare=[]
    assembled=[]
    def load(pt,key):
        return report.read(Path(pt).parent/key)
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
        if kind in ("relink","reline","case","salute","caser","greet","restate","relax","inflect","lantern","halo")+successors.LATER:
            from folio_origin import restored,calibrated
            from folio_origin import lesson
            record=lesson(model,load) if kind in successors.SPEAKER else model
            candidate=calibrated(record,load) if kind in successors.SPEAKER else record
            donor=restored(candidate,load)
            expected=d["stage"]
            assert kind==expected
            screen=report.read(root/"render_check.json")
            if kind in ("relink","case","salute","caser","greet","restate","relax","inflect","lantern","halo")+successors.LATER:
                from folio_origin import practice
                dock,line=practice(donor,load)
            else:
                line=donor
                dock=load(donor["checkpoint_parent"],"dock.json")
            assert dock["verified"] and d["dock"]==dock["sha256"]==line["source"]
            course=load(line["checkpoint"],"practice.json")
            assert course["sha256"]==line["teacher"]
            assert not {x[k] for x in people for k in ("name","corrected")}&set(course["practice"])
            assert screen["device"]==report.read(root/"clean.json")["light"][0]
            assembled.append(dict(run=str(root),model=kind,seed=seed,sha256=d["sha256"],
                                 donor=model["source"],**screen))
        elif kind=="dock":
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
        origin={"relink":"folio","reline":"trailline"}.get(kind)
        if origin and (seed,origin,mode) in by:
            new=by[seed,kind,mode]
            old=by[seed,origin,mode]
            assert new["scene"]==old["scene"]
            donor=next(z for z in assembled if z["sha256"]==new["sha256"])
            assert donor["donor"]==old["sha256"]
            gain=(new["visits"]-old["visits"])*100/240
            compare.append(dict(seed=seed,model=kind,prior=origin,mode=mode,scene=new["scene"],
                           old=old["visits"],new=new["visits"],gain=gain,old_unsafe=old["unsafe"],
                           new_unsafe=new["unsafe"],qualified=new["passed"] and gain>=(0 if mode=="foreign" else 50)))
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
    audit_cases(by)
    audit_salute(by)
    import caser_scores
    caser_scores.audit(by)
    if values:
        report.output("penpal.csv",values)
    if controls:
        report.output("penpal_control.csv",controls)
    if assembled:
        report.output("penpal_render.csv",assembled)
    if compare:
        report.output("penpal_repair.csv",compare)


if __name__=="__main__":
    emit()
