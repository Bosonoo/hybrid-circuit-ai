"""TYPEFOCUS. Verify published aggregates against private readbacks."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import typefocus_run as prior
import typefocus_exam as tc


def inspect(t,h,a,i):
    old=prior.folder(h,a,i)
    if (old/"settings.json").exists():
        assert report.read((old/"settings.json").relative_to(h))==prior.settings(h,a,i)
        assert not (old/"result.json").exists()
        t["stopped"].append(dict(actor=a,seed=i,setup=tc.digest(old/"settings.json"),reason="pre_output_layout"))
    p=tc.folder(h,a,i)
    present=lambda f:(p/(f+".json")).exists()
    if not present("settings"):
        return
    read=lambda f:report.read((p/(f+".json")).relative_to(h))
    cfg=read("settings")
    assert cfg==tc.settings(h,a,i)
    meta=dict(actor=a,seed=i)
    seal=tc.digest(p/"settings.json")
    full=present("result")
    verified=present("restart")
    assert not verified or full
    t["sources"].append(dict(**meta,setup=seal,complete=int(full),replayed=int(verified),
       parent=cfg["page"],jobs=cfg["job"],code=tc.signature(cfg["code"]),cases=cfg["conditions"],
       result=tc.digest(p/"result.json") if full else ""))
    if not full:
        return
    x=read("result")
    assert x["setup"]==seal and tc.check(x["events"],x["reads"])==x["totals"]
    if verified:
        assert read("restart")==dict(replay=tc.digest(p/"result.json"))
    for row in x["events"]:
        if row["available"]:
            st,q,j,d=(row[k] for k in ("side","q","j","draw"))
            site=tc.pg.folder(h,a,i) if st>=0 else tc.pr.folder(h,a,i,"joint")
            key=tc.task.name(j,d,st,q,"own") if st>=0 else tc.pr.task.key(j,d,q-4,"own")
            source=site/(key+".json")
            receipt=report.read(source.relative_to(h))
            assert tc.digest(source)==row["receipt"]
            assert row["access"]==receipt["record"]["access"]
            assert row["reply"]==receipt["record"]["output"]
            assert row["physical"]==receipt["counts" if st>=0 else "score"]["hit"]
    t["events"].extend(dict(**meta,**r) for r in x["events"])
    t["reading"].extend(dict(**meta,**r) for r in x["reads"])
    t["summary"].extend(dict(**meta,**r,surface=x["totals"]["surface"],replayed=int(verified)) for r in x["totals"]["rows"])


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in tc.task.c.ACTORS:
            inspect(t,report.DATA,a,i)
    for k,rows in t.items():
        for j in range(0,len(rows),1150):
            dest="typefocus_"+k+"_%02d.csv"%(1+j//1150)
            report.output(dest,rows[j:j+1150])
            assert (report.HERE/"metrics"/dest).stat().st_size<940000
    print("TYPEFOCUS",len(t["sources"]),len(t["events"]),len(t["reading"]))


if __name__=="__main__":
    emit()
