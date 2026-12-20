"""LIGHTBOXR. Add two evaluation fonts, retain the unmodified ALMANAC bodies."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lightbox_fit import restored as previous
from lightboxr_fit import restored,BASE,WIRES,atlas,signature,digest,receipt,mark
from lightbox_cell import Projection,OLD
from almanac_run import (examples,sign,restore,comparisons,settings,physical,observe,save_trace,
     store,load,electrodes,verify_parent,ACTIONS,FAMILIES,TASKS)
from keyway_cell import align

CONFIRM="a67979dd26869c078003088ea2989ed5bf6db11852841440b9ef5aea04e7e33a"
OTHER="7a7f22e847b682b2be8b99a7e52b2788956e0672e68e19fbf4dc891c357b1e6b"
EYES=(OLD,*WIRES,"former")
SCENES=("familiar","font","small","new","another")
ACTUATED=("font","new","another")


def cases(name):
    rows=list(examples("familiar" if name=="familiar" else "font"))
    for row in rows:
        row["face"]=2*SCENES.index(name)+row["face"]%2
    return rows


def images(root):
    previous,key=atlas(root)
    other=np.load(root/"v2lightboxfaces/faces.npy",allow_pickle=False)
    assert key==BASE and mark(other.tobytes())==CONFIRM
    assert load(root/"v2lightboxfaces/settings.json")["sha256"]==CONFIRM
    x=np.load(root/"v2lightboxrheld/faces.npy",allow_pickle=False)
    assert x.shape==(2,95,16,8) and mark(x.tobytes())==OTHER
    assert load(root/"v2lightboxrheld/settings.json")["sha256"]==OTHER
    return np.concatenate((previous,other,x))


def setup(parent,proof):
    return dict(prior=signature(parent),wires=list(EYES),experiments=list(SCENES),weights=proof,
        physical=list(ACTUATED),original=BASE,extra=CONFIRM,additional=OTHER,questions=list(TASKS),hand="across",
        folders={k:sign(cases(k)) for k in SCENES},
        source={n:receipt(n) for n in ("lightboxr_raster","lightboxr_fit","lightboxr_run","lightbox_raster","lightbox_fit","lightbox_cell","lightbox_run",
                     "almanac_run","almanac_sense","almanac_cell","almanac_world","keyway_cell")})


def alphabet(weights,bank):
    indexes=align(weights,255-bank.reshape(-1,16,8)).reshape(-1,95)
    return [dict(exact=int((v==np.arange(95)).sum()),errors=np.flatnonzero(v!=np.arange(95)).tolist(),
                 identity=mark(v.tobytes())) for v in indexes]


def scan(actor,bank,net,where,name,wire):
    t=time.monotonic()
    stories=cases(name)
    batch,meta=observe(actor,bank,stories,True)
    result=comparisons(net,batch,electrodes(actor),"across")
    assert meta["restored"]==288 and result["replay"]==288
    reproduced=0
    if wire==OLD and name in ("familiar","font"):
        ref=load(where/(name+".json"))
        assert meta==ref["sense"] and result==ref["receipts"]["across"]
        reproduced=288
    return dict(panel=name,eye=wire,sense=meta,answer=result["answer"],control=result["bypass"],
                replay=reproduced,states=[result["origin"],result["after"]],seconds=time.monotonic()-t)


def play(actor,bank,name,path,answers):
    t=time.monotonic()
    record=[]
    log=[]
    for d,replies in zip(cases(name),answers,strict=True):
        for task in ACTIONS:
            trace,meta=physical(actor,bank,d,replies[TASKS.index(task)],task)
            record.append(dict(index=d["index"],task=task,**meta))
            log.append(trace)
    return dict(name=name,rows=record,seconds=time.monotonic()-t,
                checksum=save_trace(path,log),answer=signature(answers))


@torch.inference_mode()
def run(root,family,i):
    actor,base,heads,cfg=restore(root,family,i)
    before=root/("v2almanac"+family+str(i))
    assert load(before/"settings.json")==settings(cfg,heads)
    eyes,proof=restored(root,i)
    old,older=previous(root,i)
    eyes["former"]=old["local"]
    proof["former"]=older["local"]
    earlier=root/("v2lightbox"+family+str(i))
    baseline=load(earlier/"complete.json")
    bank=images(root)
    assert np.array_equal(base,bank[:6])
    folder=root/("v2lightboxr"+family+str(i))
    folder.mkdir(exist_ok=True)
    record=folder/"settings.json"
    config=setup(load(before/"settings.json"),proof)
    if not record.exists():
        store(record,config)
    assert load(record)==config
    tag=signature(config)
    original=actor.w
    log={}
    for wire in EYES:
        actor.w=original if wire==OLD else Projection(eyes[wire])
        p=folder/(wire+"_glyphs.json")
        array=dict(setup=tag,eye=wire,scores=alphabet(actor.w,bank))
        if not p.exists():
            store(p,array)
        assert load(p)==array
        log[p.stem]=digest(p)
        print(family,i,wire,[z["exact"] for z in array["scores"]],flush=True)
        for name in SCENES:
            target=folder/(wire+"_"+name+".json")
            if not target.exists():
                block=scan(actor,bank,heads["across"],before,name,wire)
                verify_parent(actor,cfg)
                store(target,dict(setup=tag,**block))
            doc=load(target)
            assert doc["setup"]==tag and doc["sense"]["course"]==config["folders"][name]
            if wire in ("former",OLD) and name!="another":
                ref=earlier/(("local" if wire=="former" else OLD)+"_"+name+".json")
                assert baseline[ref.stem]==digest(ref)
                original_trial=load(ref)
                for k in ("sense","answer","control","states"):
                    assert doc[k]==original_trial[k]
            log[target.stem]=digest(target)
            print(wire,name,doc["sense"]["optical"],round(doc["seconds"],2),flush=True)
            if wire=="local" and name in ACTUATED:
                pad=folder/("pad_"+name+".json")
                if not pad.exists():
                    result=play(actor,bank,name,pad.with_suffix(".private"),doc["answer"])
                    store(pad,dict(setup=tag,**result))
                assert load(pad)["setup"]==tag and load(pad)["answer"]==signature(doc["answer"])
                log[pad.stem]=digest(pad)
    actor.w=original
    verify_parent(actor,cfg)
    target=folder/"complete.json"
    if not target.exists():
        store(target,log)
    assert load(target)==log


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
