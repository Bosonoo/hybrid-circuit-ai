"""Audit all proposed, requested and applied timer edges on both fixed decks."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from bell_grade import grade,summary
from bell_scores import read,verify


ORIGINS={"dev":21590021,"transfer":21700711}


def resume(root,cfg,which):
    tag=which+"replay"
    replay=root+"again"
    if not (report.DATA/replay/(tag+".json")).is_file():
        return None
    cut=read(root,which+"cut")
    rec=read(replay,tag)
    assert rec["n"]==32 and rec["ticks"]==10 and rec["sha256"]==cfg["sha256"]
    assert rec["previous"]==root and rec["back"]==cut["sha256"]
    assert rec["observations"]==cut["future"] and cfg["sha256"]==cut["source"]
    if which:
        assert 0<cut["pending"]<=32
    return rec["bitwise"]


def observed(root,cfg):
    assert cfg["origin"]==ORIGINS[cfg["split"]] and not any(
        cfg[k] for k in ("os_input","updates","guard","usd","practice"))
    seed,arm=cfg["seed"],cfg["arm"]
    assert arm in ("charge","compensated","nominal","base")
    base=arm=="base"
    meta=read(Path(cfg["checkpoint"]).parent,"roundtrip" if base else arm)
    assert (meta["sha256"],meta["seed"])==(cfg["sha256"],seed)
    record={k:cfg[k] for k in ("seed","split","device","arm","delay","sha256","seconds")}
    record["run"]=root
    assert len(cfg["readings"])==(8 if base else 20)
    if not base:
        n=28 if cfg["delay"] else 26
        assert meta["dimensions"]["state"]["timing"]==n and meta["state"]==n
        assert meta["verified"] and meta["added"]==200 and meta["fixed"]==88
        assert not any(meta["errors"])
        if cfg["delay"]:
            earlier=read(Path(meta["checkpoint_parent"]).parent,arm)
            assert earlier["sha256"]==meta["earlier"] and meta["source"]==earlier["source"]
            assert earlier["fixture"]["answers"]==meta["fixture"]["answers"]
            assert earlier["donor"]==meta["donor"]
        record.update(live=n,old=meta["fixture"]["correct"],back=resume(root,cfg,""))
        if cfg["delay"]:
            record["pending"]=resume(root,cfg,"pending_") if cfg["cut_pending"] else False
    return record


def match(early,late):
    assert len(early)==len(late)==128
    differences=[]
    recovered=lost=moved=0
    for original,revised in zip(early,late,strict=True):
        assert all(original[k]==revised[k] for k in
            ("i","time","due","duration","onset","initial","target","start","flashes"))
        a,b=grade(original),grade(revised)
        recovered+=int(b["applied_joint"] and not a["applied_joint"])
        lost+=int(a["applied_joint"] and not b["applied_joint"])
        moved+=int(original["motion"]!=revised["motion"] or original["cursor"]!=revised["cursor"])
        if original["applied"]!=revised["applied"]:
            differences.append((original,revised))
    return dict(recovered=recovered,lost=lost,changed_motion=moved,event_differences=len(differences)),differences


def emit():
    seen={}
    controls={}
    panels=[]
    visits={}
    params=[]
    errors=[]
    for p in sorted(report.DATA.glob("v2dual*/bell_session.json")):
        root=p.parent.name
        cfg=read(root,"bell_session")
        meta=observed(root,cfg)
        split,i,arm,rev,dev=cfg["split"],cfg["seed"],cfg["arm"],cfg["delay"],cfg["device"]
        key=split,i,arm,rev,dev
        assert key not in visits
        visits[key]=meta
        params.append(meta)
        cells=defaultdict(list)
        for ref in cfg["readings"]:
            clock,case=ref["clock"],ref["case"]
            z=read(root,clock+"_"+case)
            assert all(z[k]==v for k,v in ref.items())
            assert seen.setdefault((split,clock),ref["proof"])==ref["proof"]
            rows=z["rows"]
            assert [x["i"] for x in rows]==list(range(32))
            for row in rows:
                verify(row,case)
                g=grade(row)
                if case=="pair" and not (g["complete"] and (not g["applied_distinct"] or g["applied_ordered"])):
                    errors.append(dict(seed=i,run=root,clock=clock,split=split,arm=arm,delay=rev,
                        i=row["i"],onset=row["onset"],due=row["due"],target=row["target"],
                        raw=[(row["time"][k],v) for k,v in row["rise"]],
                        proposal=[(row["time"][k],v) for k,v in row["proposed"]],
                        actual=[(row["time"][k],v) for k,v in row["applied"]],
                        count=g["count"],distance=g["distance"],safe=g["safe"],ordered=g["applied_ordered"]))
            score=summary(rows)
            assert score==z["metrics"] and score["reverse"]==16
            panels.append(dict(seed=i,run=root,clock=clock,split=split,arm=arm,delay=rev,case=case,**score))
            cells[case].extend(rows)
        assert set(cells)==({"pair","plain"} if arm=="base" else {"pair","only_a","only_b","neither","impostor"})
        for k,v in cells.items():
            assert len(v)==128
            controls[key,k]=v
    result=[]
    paired=[]
    for key,info in visits.items():
        split,i,arm,rev,dev=key
        for (same,case),rows in controls.items():
            if same!=key:
                continue
            score=summary(rows)
            cards=[c for c in panels if c["run"]==info["run"] and c["case"]==case]
            assert len(cards)==4
            control=controls.get(((split,i,"base",False,dev),"pair"))
            trial=dict(**info,case=case,clocks=sum(x["timing_met"] for x in cards),**score)
            if control:
                parent=summary(control)
                delta=100*(score["hit"]-parent["hit"])/(score["regular"]+score["faint"])
                motor=(delta>=-3 and score["regular_hit"]>=.95*score["regular"] and
                    score["faint_hit"]>=.85*score["faint"] and score["quiet"]>=.99*score["quiet_n"]
                    and score["hold"]<=1.)
                timing=(all(c["timing_met"] for c in cards) and score["proposed_simultaneous"]==0 and
                        score["keys"]<=score["wanted"])
                aux=(case=="impostor" or min(score["count"],score["distance"])>=.90*score["n"])
                trial.update(change=delta,motor=motor)
                if arm!="base":
                    trial.update(passed=bool(motor and timing and aux),aux=aux)
            result.append(trial)
            if not rev or case!="pair":
                continue
            previous=(split,i,arm,False,dev)
            if (previous,case) not in controls:
                continue
            old=controls[previous,case]
            before=summary(old)
            diff,_=match(old,rows)
            diff.update(ordered_gain=score["applied_ordered"]-before["applied_ordered"],
                    safety_gain=score["safe"]-before["safe"],gain=score["applied_joint"]-before["applied_joint"])
            assert diff["gain"]==diff["recovered"]-diff["lost"]
            paired.append(dict(seed=i,split=split,arm=arm,device=dev,run=info["run"],
                       control=visits[previous]["run"],**diff))
    for z in paired:
        trials=[v for v in result if v["run"]==z["run"]]
        if trials and "passed" in trials[0]:
            valid=(all(v["passed"] for v in trials) and z["gain"]>0 and
                   z["ordered_gain"]>=0 and z["safety_gain"]>=0)
            if trials[0].get("back") is not None and trials[0].get("pending") is not None:
                z["passes"]=valid and trials[0]["back"] and trials[0]["pending"]
    for label,table in (("checks",params),("panels",panels),("results",result),
                        ("paired",paired),("failures",errors)):
        if table:
            report.output("bellr_"+label+".csv",table)


if __name__=="__main__":
    emit()
