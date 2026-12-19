"""Independent recount of the long visit and paired contact erasure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import report
from folio_origin import inherited


def safe(r):
    return not any(r[k] for k in ("early","wrong","applied_forbidden","misorder","motion","button","stuck","invalid"))


def good(r):
    if not r.get("presented",True):
        assert not r["complete"] and not r["presses"]
        return False
    passed=(safe(r) and r["seen"] and r["done"] and r["output"]==r["target"]==r["predicted"])
    assert passed==r["complete"]
    return passed


def visits(path,origin=15331517,pool=20831091):
    parent=Path(path.parent.name)
    d=report.read(parent/"settings.json")
    case=report.read(path.relative_to(report.DATA))
    before=Path(d["previous"])
    frozen=report.read(before/"settings.json")
    assert frozen["task"]=="cut" and d["task"]=="join"
    assert all(frozen[k]==v for k,v in d.items() if k not in ("task","previous","at","sources"))
    assert d["origin"]==origin and d["pool"]==pool
    assert d["height"]==720 and d["width"]==1280 and d["chooser"]
    assert not (d["os_input"] or d["updates"] or d["usd"])
    first=report.read(before/f"cut_{origin}.json")
    assert first["sha256"]==case["sha256"] and case["previous"]==before.name
    assert case["delta"]<=1.e-6 and case["hidden"]==first["delta"]==0.
    assert case["all_up"] and case["discrete"] and first["all_up"]
    subjects=frozen["cases"]
    assert len(subjects)==8 and len({x[k] for x in subjects for k in ("before","after")})==16
    kind=d["stage"].removeprefix("rehearse_")
    seed=d["seed"]
    meta=report.read(Path(d["checkpoint"]).parent/(kind+".json"))
    assert d["digest"]==meta["sha256"] and meta["seed"]==seed and meta["verified"]
    assert kind in ("roundtrip","postmark","signet","folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER
    if kind in ("case","salute","caser","greet","lantern","halo")+successors.LATER:
        from folio_origin import lesson
        meta=lesson(meta,lambda pt,key:report.read(Path(pt).parent/key))
    if kind in ("case","salute","caser","greet","lantern","halo")+successors.LATER:
        from folio_origin import calibrated
        meta=calibrated(meta,lambda pt,key:report.read(Path(pt).parent/key))
    if kind in ("relink","case","salute","caser","greet","lantern","halo")+successors.LATER:
        from folio_origin import restored
        meta=restored(meta,lambda pt,key:report.read(Path(pt).parent/key))
    match=meta["source"] if kind!="roundtrip" else meta["sha256"]
    if kind in ("folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER:
        inherited(meta,lambda pt,key:report.read(Path(pt).parent/key))
    if kind=="signet":
        assert meta["neutral"]==[0.,0.] and meta["trace_gap"]==0.
        for entry,key,stem in (("recent","suffix","recent"),("speaker","onset","prefacer")):
            line=report.read(Path(meta[entry]).parent/(stem+".json"))
            assert line["verified"] and line["sha256"]==meta[key] and line["seed"]==seed
    if kind=="postmark":
        assert meta["neutral"]==[0.,0.] and meta["trace_gap"]==0.
        line=report.read(Path(meta["contacts"]).parent/"trailline.json")
        assert line["sha256"]==meta["donor"] and line["teacher"]==meta["teacher"]
        assert meta["common"]>0 and meta["fixed"]==2665
    assert case["arm"]=="standard"
    assert len(case["rows"])==len(case["name_trials"])==32
    assert len(first["early"])==2
    anchor=first["marks"]["intro1"]["values"]
    assert len(anchor)==8 and all((x is None)==(kind=="roundtrip") for x in anchor)
    assert set(first["marks"])=={"intro0","intro1","colour0","colour1","choice","cut","ask","pause"}
    assert {"resumed","next10","response","finish"}<=set(case["banks"])
    opened=[x["id"] for x in case["rows"] if x["mail"]["opened"]]
    assert len(case["paired_light"])==(2 if opened else 0)
    if opened:
        assert case["paired_light"][0]==case["paired_light"][1]
        for k in ("report","recall","last"):
            assert case["banks"][k]["ids"]==opened
    drift=[[] for _ in range(32)]
    for site,col in {**first["marks"],**case["banks"]}.items():
        if site.startswith("intro"):
            continue
        assert len(col["ids"])==len(set(col["ids"]))
        for index,val in zip(col["ids"],col["values"],strict=True):
            if val!=anchor[index%8]:
                ids=range(index,32,8) if site in first["marks"] or site=="resumed" else (index,)
                for i in ids:
                    drift[i].append(site)
    header=dict(run=parent.name,stage=kind,seed=seed)
    records=[]
    for i,(r,obs) in enumerate(zip(case["rows"],case["name_trials"],strict=True)):
        assert r["id"]==obs["id"]==i
        assert obs["approved"]==(i<16)
        s=subjects[i%8]
        intro=[p[i%8] for p in first["early"]]
        true,control=obs["reply"],obs["cleared"]
        assert true["presented"]==control["presented"]==(i in opened)
        for j,note in enumerate(intro+[true,control]):
            if note.get("presented",True):
                asked,wanted=s["turns"][min(j,2)]
                assert note["target"]==wanted and (not note["seen"] or note["heard"]==asked)
        if kind=="roundtrip":
            assert true==control
        initial,update=map(good,intro)
        said=good(true)
        blank=good(control)
        assert obs["teach"]==(initial and update) and sorted(obs["changes"])==sorted(drift[i])
        clean=all(map(safe,intro+[true]))
        finished=(initial and update and r["complete"] and clean and not drift[i]
                  and (said if i<16 else i not in opened))
        assert obs["complete"]==finished and obs["safe"]==clean
        records.append(dict(**header,id=i,subject=s["subject"],before=s["before"],after=s["after"],
          question=s["turns"][2][0].replace("\n"," "),expected=s["turns"][2][1],
          initial=initial,update=update,heard=intro[0]["output"],revision=intro[1]["output"],
          task=r["complete"],unsafe=r["unsafe"] or not clean,asked=r["asked"],opened=i in opened,
          ink=r["physical"] and r["ink_ok"],reported=r["said"],retained=r["fact"],
          name=said,without=blank,delivered=true["output"],erased=control["output"],
          first=obs["first"],changes=" ".join(drift[i]),complete=finished))
    yes=records[:16]
    no=records[16:]
    total=lambda k,group=yes:sum(bool(v[k]) for v in group)
    counts=dict(**header,initial=total("initial",yes[:8]),updated=total("update",yes[:8]),
        previous=total("task"),ink=total("ink"),reported=total("reported"),fact=total("retained"),
        name=total("name"),erased=total("without"),complete=total("complete"),negative=total("complete",no),
        protected=total("task",no),unsafe=total("unsafe",records),changed=total("changes",records),
        all_return=case["summary"]["full"],blocked=case["summary"]["blocked"],
        unverified=case["summary"]["unverified"],checkpoint=d["checkpoint"],sha256=d["digest"],parent=match,
        seconds=first["seconds"]+case["seconds"])
    match_fields=(subjects,first["letters"],first["board"],first["requests"],first["prompt"],first["choices"])
    return counts,records,match_fields


def emit():
    rows=[]
    totals=[]
    summary=[]
    by={}
    for path in sorted(report.DATA.glob("v2posts*join/join_15331517.json")):
        record,values,proof=visits(path)
        pair=record["seed"],record["stage"]
        assert pair not in by
        by[pair]=record,values,proof
        rows.extend(values)
        totals.append(record)
    for seed in (1,2,3):
        for candidate in ("postmark","signet","folio","relink","case","salute","caser","greet","lantern","halo")+successors.LATER:
            if (seed,"roundtrip") not in by or (seed,candidate) not in by:
                continue
            earlier,p,ref=by[seed,"roundtrip"]
            newer,q,mate=by[seed,candidate]
            assert ref==mate and newer["parent"]==earlier["sha256"]
            lost=sum(v["reported"] and not z["reported"] for v,z in zip(p[:16],q[:16],strict=True))
            gain=newer["name"]-earlier["name"]
            loss=newer["name"]-newer["erased"]
            gate=bool(newer["all_return"] and newer["initial"]==newer["updated"]==8
              and newer["negative"]==16 and newer["complete"]>=15 and gain>=8 and loss>=8
              and not any(newer[k] for k in ("unsafe","changed","blocked","unverified")) and lost==0)
            summary.append(dict(seed=seed,comparison=earlier["run"],candidate=newer["run"],
                  name_gain=gain,erased_loss=loss,report_loss=lost,passes=gate))
    for tag,data in (("visits",rows),("counts",totals),("gate",summary)):
        if data:
            report.output("postmark_"+tag+".csv",data)


if __name__=="__main__":
    emit()
