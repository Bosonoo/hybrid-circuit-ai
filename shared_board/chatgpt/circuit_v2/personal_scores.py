"""Summarise completed personal memory checks. Never open a model or trajectory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def emit():
    import overnight_scores
    import consent_scores
    overnight_scores.emit()
    consent_scores.emit()
    import house_scores
    house_scores.emit()
    import chip_scores
    chip_scores.emit()
    import keep_scores
    import adaptation_scores
    keep_scores.emit()
    adaptation_scores.emit()
    import series_scores
    series_scores.emit()
    import two_scores
    two_scores.emit()
    import pause_scores
    pause_scores.emit()
    import steady_scores
    steady_scores.emit()
    import say_scores
    say_scores.emit()
    import return_scores
    return_scores.emit()
    import mid_scores
    mid_scores.emit()
    import lagoon_scores
    lagoon_scores.emit()
    import rejoin_scores
    rejoin_scores.emit()
    import inhibit_scores
    inhibit_scores.emit()
    import lesson_scores
    lesson_scores.emit()
    import pane_scores
    pane_scores.emit()
    import origin_scores
    origin_scores.emit()
    import phase_scores
    phase_scores.emit()
    import motion_lens_scores
    motion_lens_scores.emit()
    import site_scores
    site_scores.emit()
    import room_scores
    room_scores.emit()
    import proofread_scores
    proofread_scores.emit()
    import preamble_scores
    preamble_scores.emit()
    import kernel_scores,wall_scores,tile_scores,canvas_scores
    kernel_scores.emit()
    wall_scores.emit()
    tile_scores.emit()
    canvas_scores.emit()
    import mirror_scores,scribe_scores
    mirror_scores.emit()
    scribe_scores.emit()
    import contact_scores
    contact_scores.emit()
    import readback_scores
    readback_scores.emit()
    import width_scores
    width_scores.emit()
    stats=[]
    for p in sorted(report.DATA.glob("v2*/slow_zero.json")):
        d=read(p)
        assert not d["os_input"] and d["usd"]==0.
        for s,c in zip(d["stats"],d["comparison"],strict=True):
            assert s["salt"]==c["salt"]
            stats.append(dict(run=p.parent.name,model=d["tag"],salt=c["salt"],matched=c["matched"],
                  maximum=c["maximum"],different=len(c["discrepancies"]),previous=c["previous"],
                  **report.subset(s,"passed failed main2_recall main3_old main3_changed main3_added "
                      "main3_stale main2_joint main3_joint blank2_recall cross2_donor raw2_recall "
                      "keep_name keep_cup keep_draw")))
    if stats:
        report.output("personal_reference.csv",stats)
    direct=[]
    for p in sorted(report.DATA.glob("v2*/alias_stress.json")):
        d=read(p)
        assert d["privileged"] and d["direct"]
        for panel in d["panels"]:
            for arm,x in panel["trials"].items():
                direct.append(dict(run=p.parent.name,seed=d["seed"],origin=d["origin"],checkpoint=d["checkpoint"],
                               count=panel["count"],n=panel["n"],arm=arm,**x))
    if direct:
        report.output("alias_capacity.csv",direct)
    scan=[]
    for p in sorted(report.DATA.glob("v2*/alias_check.json")):
        d=read(p)
        for q in d["rows"]:
            z={k:v for k,v in q.items() if k not in ("write","query")}
            scan.append(dict(run=p.parent.name,origin=d["origin"],checkpoint=d["checkpoint"],
                      layouts=d["n"],**z))
    if scan:
        report.output("alias_checks.csv",scan)


if __name__=="__main__":
    emit()
