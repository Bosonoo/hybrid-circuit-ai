"""Check training and immutable provenance before any LONGVIEW response."""
from pathlib import Path
import json
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))

from longview_train import (STEPS,BATCH,TICKS,WIDTH,ARMS,VIEWS,ALPHABET,torch,count,setup,checksum,
   signature,digest,sources,Longview,reserve)
from hinge_train import FAMILIES,make,Refrain
from ribbon_port import SheetAlphabet
from book_reply import Reader


def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def origin(root,arm,i):
    from orchard_load import verify as verified
    name=arm+str(i)
    folder=root/("v2orchardfitplain"+name)
    data=root/("v2orcharddata"+str(i))
    cfg=json.loads((folder/"settings.json").read_bytes())
    base=root/("v2refrainfit"+name)
    assert cfg["view"]=="plain" and cfg["row"]==3
    assert cfg["package"]==digest(data/"settings.json")
    assert cfg["data"]==digest(data/"stream.u16")
    assert (base/"arrived").is_file() and (folder/"arrived").is_file()
    final=verified(cfg,lines(folder/"progress.jsonl"),json.loads((folder/"proof.json").read_bytes()),
                   digest(base/"parameters.f32"),arm[:4],name[4:])
    assert digest(folder/"parameters.f32")==final["sha256"]
    return folder,final["sha256"]


def verify(cfg,events,evidence,base,arm,i,view):
    assert arm in ARMS and view in VIEWS and i in (1,2,3)
    assert cfg["family"]==arm[4:] and cfg["mode"]==arm[:4] and cfg["seed"]==i
    assert cfg["condition"]==reserve() and cfg["alphabet"]==ALPHABET and cfg["view"]==view
    assert cfg["origin"]==base and cfg["code"]==sources()
    assert (cfg["steps"],cfg["batch"],cfg["length"])==(STEPS,BATCH,TICKS)
    assert events[0]["kind"]=="start" and events[0]["step"]==100 and events[0]["config"]==signature(cfg)
    assert evidence["target_step"]==110 and evidence["n"]==BATCH*TICKS*10
    restart,=[r for r in events if r["kind"]=="restart"]
    assert restart["exact"] and restart["signature"]==signature(evidence)
    final=events[-1]
    assert final["kind"]=="finished" and final["through"]==STEPS and final["from_step"]==100
    assert sum(r["n"] for r in events if r["kind"]=="train")==STEPS-100
    assert cfg["initial"]["exact"] and cfg["initial"]["extra_state"]==2*WIDTH+2
    assert cfg["lr"]==[.00006 if arm[4:]=="balladlarge" else .00015,.0003]
    assert all(math.isfinite(r["max_grad"]) and math.isfinite(r["loss"]) for r in events if r["kind"]=="train")
    return final


def last(root,arm,i,view):
    tag=view+arm+str(i)
    folder=root/("v2longviewfit"+tag)
    prior=root/("v2longviewpre"+tag)
    assert (folder/"arrived").exists()
    cfg=json.loads((folder/"settings.json").read_bytes())
    assert cfg==json.loads((prior/"settings.json").read_bytes())
    assert cfg["audit"]==digest(root/("v2longviewaudit"+str(i))/"settings.json")
    steps=lines(folder/"progress.jsonl")
    proof=json.loads((folder/"proof.json").read_bytes())
    assert proof==json.loads((prior/"proof.json").read_bytes())
    _,parent=origin(root,arm,i)
    end=verify(cfg,steps,proof,parent,arm,i,view)
    ck,=[r for r in steps if r["kind"]=="checkpoint"]
    path=folder/("u%06d.pt"%STEPS)
    assert ck["step"]==STEPS and ck["sha256"]==digest(path)
    return cfg,end,path,ck["sha256"]


def prepared(root,arm,i,view):
    if view=="original":
        from orchard_load import prepared as previous
        return previous(root,arm[4:]+str(i),arm[:4],"plain")
    cfg,end,path,proof=last(root,arm,i,view)
    setup("cpu",i)
    size,kind=FAMILIES[arm[4:]]
    base=make(kind,size,False) if arm.startswith("bare") else Refrain(size,False,1)
    net=Longview(base,view)
    assert count(net)==cfg["count"] and cfg["extra"]==count(net.goal)
    assert cfg["peak_decay"]==net.goal.decay
    # Load local, hash-checked state without executing arbitrary objects.
    bank=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    assert bank["step"]==STEPS and bank["hash"]==signature(cfg)
    net.load_state_dict(bank["model"])
    assert checksum(net)==end["sha256"]
    del bank
    net.eval().requires_grad_(False)
    alpha=root/"v2books/edition1/alphabet.json"
    assert digest(alpha)==ALPHABET
    reader=Reader(alpha,net,i)
    port=SheetAlphabet(alpha)
    port.audit(reader)
    return reader,port,dict(model=arm[4:]+str(i),seed=i,size=size,kind=kind if arm.startswith("bare") else "refrain",
            count=cfg["count"],sha256=end["sha256"],updates=STEPS,checkpoint=proof,
            alphabet=ALPHABET,available=int(port.mask.sum()),origin=cfg["origin"],
            fit=signature(cfg),loader=digest(Path(__file__)))
