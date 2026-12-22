"""INQUIRY. Public counts, blinded rows and model fingerprints from private receipts."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import inquiry_run as r
import inquiry_transfer as desk
from inquiry_run import MODES,digest,signature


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
        transfer=int(exists("transfer")),replayed=int(exists("transfer_restart")),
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
    if exists("transfer_setup"):
        inp=read("transfer_setup")
        assert inp==desk.config(h,a,i)
    if exists("transfer"):
        tr=read("transfer")
        assert tr["setup"]==digest(path/"transfer_setup.json")
        assert tr["totals"]==desk.tally(tr["rows"])
        if exists("transfer_restart"):
            assert read("transfer_restart")==dict(result=digest(path/"transfer.json"),matched=1)
        for style,g in tr["totals"].items():
            for arm,m in g.items():
                for pack in ("earlier","fresh"):
                    out["desk"].append(dict(**tag,style=style,arm=arm,pack=pack,**m[pack],
                        gate=m["gate"] if exists("transfer_restart") else -1))
        for row in tr["rows"]:
            out["reading"].append(dict(**tag,**row))


def emit():
    w=defaultdict(list)
    for i in (1,2,3):
        for a in r.probe.c.ACTORS:
            for k in (("local","gru") if a=="barebriefbase" else ("local",)):
                inspect(w,report.DATA,a,i,k)
    for key,rows in w.items():
        n=2400 if key=="reading" else 4200
        for j in range(0,len(rows),n):
            file="inquiry_"+key+"_%02d.csv"%(1+j//n)
            report.output(file,rows[j:j+n])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("INQUIRY",len(w["fits"]),len(w["history"]),len(w["reading"]))


if __name__=="__main__":
    emit()
