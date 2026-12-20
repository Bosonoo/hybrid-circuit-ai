"""Verify the complete course and restart proof before restoring a trained arm."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from orchard_train import (STEPS,TICKS,BATCH,MODES,FAMILIES,ALPHABET,count,make,Refrain,
                           setup,digest,assign,signature,sources)
from spindle_cases import lock as mark
from ribbon_port import SheetAlphabet
from book_reply import Reader


def verify(cfg,steps,proof,base,mode,tag):
    seed=int(tag[-1])
    family=tag[:-1]
    assert mode in MODES and family in FAMILIES
    assert family=="balladlarge" or mode=="bare"
    assert cfg["family"]==family and cfg["seed"]==seed and cfg["mode"]==mode
    assert cfg["condition"]==mark() and cfg["alphabet"]==ALPHABET
    assert cfg["origin"]==base and cfg["code"]==sources()
    assert (cfg["steps"],cfg["batch"],cfg["length"])==(STEPS,BATCH,TICKS)
    assert steps[0]["kind"]=="start" and steps[0]["step"]==100 and steps[0]["config"]==signature(cfg)
    assert proof["target_step"]==110 and proof["n"]==BATCH*TICKS*10
    restart,=[r for r in steps if r["kind"]=="restart"]
    assert restart["exact"] and restart["signature"]==signature(proof)
    final=steps[-1]
    assert final["kind"]=="finished" and final["through"]==STEPS and final["from_step"]==100
    assert sum(r["n"] for r in steps if r["kind"]=="train")==STEPS-100
    assert cfg["initial"]["exact_parameters"]
    assert cfg["lr"]==[.00006 if family=="balladlarge" else .00015]
    return final


def prepared(root,tag,mode,view):
    assert view in ("plain","rival")
    family=tag[:-1]
    i=int(tag[-1])
    folder=root/("v2orchardfit"+view+mode+tag)
    data=root/("v2orcharddata"+str(i))
    model=folder/"parameters.f32"
    prior=root/("v2refrainfit"+mode+tag)/"parameters.f32"
    assert (prior.parent/"arrived").is_file()
    cfg=json.loads((folder/"settings.json").read_bytes())
    steps=[json.loads(b) for b in (folder/"progress.jsonl").read_bytes().splitlines()]
    proof=json.loads((folder/"proof.json").read_bytes())
    assert cfg["view"]==view and cfg["row"]==3 and cfg["gap"]==2. and cfg["penalty"]==.5
    assert cfg["foil"]==digest(data/"rival.u16")
    assert (folder/"arrived").is_file()
    done=verify(cfg,steps,proof,digest(prior),mode,tag)
    assert digest(model)==done["sha256"]
    assert cfg["package"]==digest(data/"settings.json") and cfg["data"]==digest(data/"stream.u16")
    setup("cpu",i)
    size,kind=FAMILIES[family]
    net=make(kind,size,False) if mode=="bare" else Refrain(size,False,1)
    assign(model,net)
    assert count(net)==cfg["count"]
    net.eval().requires_grad_(False)
    alpha=root/"v2books/edition1/alphabet.json"
    assert digest(alpha)==ALPHABET
    reader=Reader(alpha,net,i)
    port=SheetAlphabet(alpha)
    port.audit(reader)
    return reader,port,dict(model=tag,seed=i,size=size,kind=kind if mode=="bare" else "refrain",
                             count=cfg["count"],sha256=done["sha256"],updates=STEPS,
                             alphabet=ALPHABET,available=int(port.mask.sum()),origin=cfg["origin"],
                             fit=signature(cfg),loader=digest(Path(__file__)))
