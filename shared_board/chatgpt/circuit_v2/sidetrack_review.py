"""SIDETRACK. Reconcile two different examiner conventions on rejected openings.

The earlier writer can spell a line and fail to submit it. PARCHMENT's
direct response has a raw spelling match. SIDETRACK requires acceptance
before there is a usable continuation. Verify the stronger and weaker
claims independently. Preserve every recorded action and invalid opening.
"""
from pathlib import Path
import sys
import time
import argparse
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidetrack_run as original
from sidetrack_run import (material,settings,folder,save,read,parent,actors,restore,ARMS,attach,
                            SETS,COUNT,digest,sig,REPLAY,choices,MODELS,ENDS,line,bundle)


def contract(cfg):
    return dict(settings=sig(cfg),original=digest(Path(original.__file__)),
                reviewer=digest(Path(__file__)),method="spelling_and_submission")


def archived(tree,r):
    s=tree["start"]
    accepted=bool(s["accepted"])
    raw=line(r,s["item"]) if s["item"]>=0 else ""
    rows=list(tree["choices"])
    facts=[]
    for event,k in (("now",0),("aside",2),("change",3)):
        before=rows[k]["direct"]
        change=event=="change"
        asked=r["changed"]+ENDS[r["second"]] if change else raw
        spelled=int(bool(before["ended"] and asked and before["text"]==sig(asked)))
        assert before["exact"]==spelled
        effective=spelled*int(accepted or change)
        if effective!=spelled:
            assert not accepted and not change and raw
        facts.append(dict(event=event,submitted=int(accepted),known=int(bool(raw)),
                          spelled=spelled,credited=effective,reference=sig(before)))
        rows[k]=dict(rows[k],direct=dict(before,exact=effective))
    return dict(tree,choices=rows),facts


@torch.inference_mode()
def run(h,a,i,restart=False):
    panels,deck=material(h)
    cfg=settings(h,a,i,deck)
    dst=folder(h,a,i)
    if not restart:
        dst.mkdir(exist_ok=True)
        if not (dst/"settings.json").is_file():
            save(dst/"settings.json",cfg)
        if not (dst/"review.json").is_file():
            save(dst/"review.json",contract(cfg))
    assert read(dst/"review.json")==contract(cfg)
    assert read(dst/"settings.json")==cfg
    source=parent(h,a,i)
    models={k:restore(source,k,read(source/"settings.json")) for k in ARMS}
    versions,atlas,_=actors(h,a,i)
    w=versions["linked"]
    joined=attach(w)
    neutral=attach(w,neutral=True)
    decision=attach(w,models["signal"])
    assert sum(x.numel() for x in joined.net.parameters())==sum(x.numel() for x in w.net.parameters())
    earlier=source/"exam"/"fresh"
    test=read(earlier/"choices.json")["receipts"]
    done={}
    verified=0
    for area in SETS:
        dest=dst/area
        if not restart:
            dest.mkdir(exist_ok=True)
        hashes=[]
        rows=[]
        for j,r in enumerate(panels[area]):
            code=j+(COUNT if area=="new" else 0)
            path=dest/("case%02d.json"%j)
            old=None
            if area=="earlier":
                prev=earlier/path.name
                assert digest(prev)==test[j]
                frozen=read(prev)
                old=dict(frozen,tree=archived(frozen["tree"],r)[0])
            if not path.exists() and not restart:
                t=time.monotonic()
                row=bundle(w,atlas,r,i,code,joined,neutral,decision,j in REPLAY,old)
                save(path,dict(setup=sig(cfg),case=sig(r),index=code,seconds=time.monotonic()-t,record=row))
            z=read(path)
            assert (z["setup"],z["case"],z["index"])==(sig(cfg),sig(r),code)
            if restart and j in REPLAY:
                assert bundle(w,atlas,r,i,code,joined,neutral,decision,True,old)==z["record"]
                verified+=1
            rows.append(z["record"])
            hashes.append(digest(path))
            if j%8==7 or not j:
                print(a,i,area,j+1,"checked" if restart else "done",flush=True)
        proposal=choices(rows,models)
        path=dest/"choices.json"
        obj=dict(setup=sig(cfg),hashes=hashes,outputs=proposal)
        if not restart and not path.exists():
            save(path,obj)
        assert read(path)==obj
        done[area]=digest(path)
    if not restart and not (dst/"result.json").exists():
        save(dst/"result.json",done)
    assert read(dst/"result.json")==done
    if restart:
        assert verified==2*len(REPLAY)
        save(dst/"restart.json",dict(checked=verified,sha=digest(dst/"result.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=MODELS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
