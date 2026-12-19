"""Bracket the 104 intended primary visits. No credit for a missing continuation."""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from atlas_failure import recount
import atlas_scores as score
import report


def interval(done,halted):
    """Completed and rejected panels are disjoint. Index by preassigned panel."""
    assert not (done.keys()&halted.keys())
    assert set(done)|set(halted)<=set(range(13))
    assert all(type(v) is int and 0<=v<=8 for v in halted.values())
    n=8*len(done)
    pending=8*(13-len(done)-len(halted))
    unseen=sum(halted.values())
    known=8*len(halted)-unseen
    assert n+pending+unseen+known==104
    out=dict(graded=n,stopped=8*len(halted),failed_at_gate=known,skipped_siblings=unseen,
             pending=pending,all_panels=pending==0,all_visits=n==104)
    for k,m in (("primary",1),("complete",2),("negative",2)):
        measured=sum(p[k] for p in done.values())
        assert 0<=measured<=n*m
        out[k]=measured
        out[k+"_ceiling"]=measured+m*(pending+unseen)
    out["excluded_by_count"]=out["primary_ceiling"]<84 or out["negative_ceiling"]<208
    return out


def collect(seed,stage="greet"):
    halted={}
    complete={}
    history=[]
    denied=[]
    stamps=set()
    for j in range(13):
        stem=f"v2atlas{stage}{seed}p{j:02d}"
        cut=Path(stem+"cut")
        origin=21810197+20011*j
        file=report.DATA/(stem+"join")/f"join_{origin}.json"
        if (report.DATA/cut/"halted.json").exists():
            assert not file.exists()
            settings=report.read(cut/"settings.json")
            assert settings["seed"]==seed and settings["panel"]==j and settings["origin"]==origin
            assert settings["stage"]=="rehearse_"+stage and settings["study"]=="atlas"
            stamps.add(settings["digest"])
            receipt=report.read(cut/"halted.json")
            assert receipt["examiner_stopped"] and not receipt["os_input"]
            w=report.read(cut/f"workspace_{origin}.json")
            n=recount(w,settings)
            assert n==receipt["completed"]
            halted[j]=n
            for row in w["events"]:
                denied.append(dict(stage=stage,seed=seed,panel=j,origin=origin,id=row["id"],
                    history=j*8+row["id"],sha256=settings["digest"],request=row["request"],
                    read=row["read"],bound=row["bound"],selected=row["selected"],first=row["first"],
                    complete=row["complete"],ticks=row["ticks"],presses=row["actual"],
                    raw=row["raw_key_frames"],applied=row["applied_key_frames"],lifts=row["lifts"],
                    held=row["held"],unsafe=row["unsafe"],blocked=row["blocked"]))
        elif file.is_file():
            stats,rows,_=score.collect(file)
            assert stats["panel"]==j and stats["seed"]==seed and stats["stage"]==stage
            complete[j]=stats
            history.extend(rows)
            stamps.update(r["sha256"] for r in rows)
    if not stamps:
        return None,[]
    assert len(stamps)==1
    stamp=stamps.pop()
    assert hashlib.sha256((report.DATA/f"v2{stage}{seed}"/"deploy.pt").read_bytes()).hexdigest()==stamp
    details=score.totals(dict(seed=seed,stage=stage,group="all"),history)
    counts=interval(complete,halted)
    assert counts["primary"]==details["primary"] and counts["graded"]==details["n"]
    assert counts["complete"]==details["full"] and counts["negative"]==details["protected"]
    out=dict(seed=seed,stage=stage,sha256=stamp,**counts)
    out.update({k:details[k] for k in ("ink","name","erased","unsafe","held","unverified","blocks","changed",
                "initial","update","released","change","original","near","wait","both","all_four")})
    out.update({"halt_"+k:sum(r[k] for r in denied) for k in
                ("presses","lifts","unsafe","held","raw","applied","blocked")})
    return out,denied


def emit():
    rows=[]
    failures=[]
    for seed in (1,2,3):
        summary,details=collect(seed)
        if summary:
            rows.append(summary)
            failures.extend(details)
    if rows:
        report.output("atlas_bounds.csv",rows)
        report.output("atlas_halted.csv",failures)


if __name__=="__main__":
    emit()
