"""INQUIRYR. Public counts, blinded rows and model fingerprints from private receipts."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import inquiryr_run as r
from inquiryr_run import MODES,digest,signature


def inspect(out,h,a,i,k):
    path=r.folder(h,a,i,k)
    exists=lambda name:(path/(name+".json")).is_file()
    if not exists("settings"):
        return
    def read(name):
        return report.read((path/(name+".json")).relative_to(h))
    cfg=read("settings")
    assert cfg==r.config(h,a,i,k)
    tag=dict(actor=a,seed=i,kind=k)
    finished=exists("result")
    played=exists("restart")
    meta=dict(**tag,setup=signature(cfg),base=cfg["original"],course=cfg["study"],
        steps=cfg["steps"],rate=cfg["rate"],batch=cfg["batch"],clip=cfg["clip"],weight=cfg["weight"],
        initial=cfg["initial"],changed=cfg["changed"],ready=int(finished),matched=int(played),
        earlier=cfg["base"],
        score=digest(path/"result.json") if finished else "")
    out["fits"].append(meta)
    for name in r.FITS:
        if exists(name):
            fit=read(name)
            assert fit["arm"]==name and fit["setup"]==signature(cfg)
            assert fit["parameters"]==digest(path/(name+".pt"))
            out["sources"].append(dict(**tag,**{q:v for q,v in fit.items() if q!="samples"}))
            for point in fit["samples"]:
                out["training"].append(dict(**tag,arm=name,**point))
        else:
            assert not finished
    if not finished:
        assert not played
        return
    data=read("result")
    assert data["setup"]==digest(path/"settings.json")
    assert all(data["arms"][key]==digest(path/(key+".json")) for key in r.FITS)
    totals,gate=r.verify(data["tables"])
    assert data["totals"]==totals and gate==data["passed"]
    if played:
        assert read("restart")==dict(result=meta["score"],matched=1)
    for panel in r.PANELS:
        for arm in MODES:
            key=dict(**tag,panel=panel,arm=arm)
            out["summary"].append(dict(**key,**totals[panel][arm],gate=gate if played and arm=="paired" else -1))
            tbl=data["tables"][panel][arm]
            for idx in range(128):
                compact={n:sum(t<<j for j,t in enumerate(v[idx])) for n,v in tbl.items()}
                out["history"].append(dict(**key,pair=idx//2,side_id=idx%2,**compact))


def emit():
    w=defaultdict(list)
    for i in (1,2,3):
        for a in r.probe.c.ACTORS:
            for k in (("local","gru") if a=="barebriefbase" else ("local",)):
                inspect(w,report.DATA,a,i,k)
    for key,rows in w.items():
        n=3800
        for j in range(0,len(rows),n):
            file="inquiryr_"+key+"_%02d.csv"%(1+j//n)
            report.output(file,rows[j:j+n])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("INQUIRYR",len(w["fits"]),len(w["history"]))


if __name__=="__main__":
    emit()
