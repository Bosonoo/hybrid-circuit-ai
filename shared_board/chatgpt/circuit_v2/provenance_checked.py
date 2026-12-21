"""Integrity-preserving grading adapter for PROVENANCE. Separate name and probability collisions."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import provenance_run as original
from provenance_run import (design,folder,retrieve,training,read,digest,signature,grade,old,store,
                            MODES,FRESH,PARENTS,revision,execute,replay)


def names(x):
    # A fresh dictionary for the examiner. Proof keys still cover the untouched record.
    assert "collision" in x and "same_spelling" not in x
    return {("same_spelling" if k=="collision" else k):v for k,v in x.items()}


def measure(held,weights,former):
    return grade.grade([(k,x,names(z)) for k,x,z in held],weights,former)


def adapter(meta):
    return dict(setup=signature(meta),code=digest(Path(__file__)),change="name_column")


def verification(h,a,i,root,get=read):
    meta=get(root/"settings.json")
    assert meta==design(h,a,i)
    assert adapter(meta)==get(root/"reporting.json")
    practice=sum([retrieve(h,a,i,panel,root,meta,get) for panel in MODES],[])
    fitted=get(root/"fit.json")
    assert fitted==training(root,practice,i)
    held=sum([retrieve(h,a,i,panel,root,meta,get) for panel in FRESH],[])
    former=read(old.folder(h,a,i)/"fit.json")["weights"]["learned"]
    proof,decision=measure(held,fitted["weights"],former)
    return (dict(settings=digest(root/"settings.json"),fit=digest(root/"fit.json"),
               adapter=digest(root/"reporting.json"),panels=[digest(root/(v+".json")) for v in FRESH],
               score=signature(proof),decision=decision,entries=len(held)),proof,practice)


@torch.inference_mode()
def run(h,a,i,phase):
    cfg=design(h,a,i)
    root=folder(h,a,i)
    assert read(root/"settings.json")==cfg
    f=root/"reporting.json"
    if phase=="test" and not f.exists():
        store(f,adapter(cfg))
    assert read(f)==adapter(cfg)
    fit=read(root/"fit.json")
    assert fit["settings"]==digest(root/"settings.json")
    assert fit["panels"]==[digest(root/(p+".json")) for p in MODES]
    restored=0
    parts=None
    for panel in FRESH:
        if phase=="restart" or not (root/(panel+".json")).exists():
            if parts is None:
                writer,light,tiles,counts=old.circuit(h,a,i,old.design(h,a,i))
                writer.field=revision.Release(writer.field)
                parts=writer,light,tiles,counts
            u=execute(h,a,i,panel,root,cfg,parts,fit["weights"],phase=="restart")
            if phase=="restart":
                restored+=u
        print(a,i,panel,phase,flush=True)
    if parts is None:
        torch.set_num_threads(1)
    result,papers,_=verification(h,a,i,root)
    path=root/"result.json"
    if phase=="test" and not path.exists():
        store(path,result)
    assert read(path)==result
    if phase=="restart":
        assert restored==replay(root)["confirmed"]
        path=root/"restart.json"
        if not path.exists():
            store(path,replay(root))
        assert read(path)==replay(root)
    for x in papers["frames"]:
        print(x["frame"],*(x[k] for k in ("both","direct","refit","always","swap","current","checks",
             "repairs","spoiled","grounded","spoiled_edit","bound","needed","separated")),flush=True)
    print(a,i,phase,result["decision"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=PARENTS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("phase",choices=("test","restart"))
    run(**vars(p.parse_args()))
