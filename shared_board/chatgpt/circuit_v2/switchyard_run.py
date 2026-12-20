"""Independent choice and physical executions on the original 800 x 450 pad.

All arms recompute the observation from pixels. Only the identical frozen
language calculation is shared when collecting diagnostic choices. Each
physical trial restores one fit and its own state only.
"""
import argparse
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caravanr_train as baseline
import switchyard_train as school
from switchyard_cases import sign,audit,case,VIEWS,OLD,NEW
from switchyard_cell import perceive,decide,DRIVES,METHODS
from caravan_run import ink,carry,Trip,Hand,LIMIT,mark,grade,load
from bookplate_run import codes
from caravanr_run import save,write,receipt
from caravan_cell import decision

KEYS=tuple(x+y for x in DRIVES for y in METHODS)


def sources():
    return {k:receipt(k) for k in ("switchyard_run","switchyard_train","switchyard_cell","switchyard_cases",
        "caravan_train","caravanr_train","caravan_run","caravanr_run","caravan_world","caravan_cell",
        "bookplate_cell","frieze_run","frieze_grade","frieze_cell","penname_world","penname_cell",
        "keyway_cell","keyway_world")}


def identity(family,i,origin,earlier,hand):
    return dict(family=family,seed=i,lock=school.LOCK,code=sources(),model=origin,prior=earlier,
                hand=hand,limit=LIMIT)


def screen(bank,d):
    return Trip(bank,d["layout"],d["face"],d["prompt"])


def inspect(actor,nets,rgb,old=None):
    data,tail,symbols=perceive(actor,rgb)
    output={}
    states={}
    for drive in DRIVES:
        for method in METHODS:
            key=drive+method
            if key not in nets:
                continue
            selection,cut,held,control=decide(nets[key],data,drive,method)
            states[key]=(tail,held)
            output[key]=dict(choice=selection,bypass=cut,links=control,state=carry(tail,held))
    if old is not None:
        if data is None:
            choice,held=[0]*5,None
        else:
            z,valid=data
            held=old.receive(z["live"],valid,"serial")
            choice=decision((old.do(held[:,0]),old.actor(held[:,1]),old.site(held[:,[4,3,2]])))[0].tolist()
        output["prior"]=dict(choice=choice,state=carry(tail,held))
    return output,states,symbols


def matched_read(symbols,d):
    return int(np.array_equal(symbols,codes(d["prompt"])))


def trial(actor,bank,nets,old,d):
    rgb=screen(bank,d).frame()
    output,_,symbols=inspect(actor,nets,rgb,old)
    if d["index"]==0:
        changed=dict(d,intent=1-d["intent"],order=d["order"][::-1],
                contacts=d["contacts"][::-1],index=47,traveller=(d["traveller"]+1)%6)
        rgb2=screen(bank,changed).frame()
        twin,_,_=inspect(actor,nets,rgb2,old)
        assert np.array_equal(rgb2,rgb) and twin==output
    return dict(cases=sign(d),outputs=output,frame=mark(rgb.tobytes()),read=matched_read(symbols,d))


def make_choices(actor,bank,nets,old,path,cfg):
    for view in VIEWS:
        target=path/(view+".json")
        if not target.exists():
            t=time.perf_counter()
            rows=[trial(actor,bank,nets,old,d) for d in case(view)]
            write(target,dict(setting=cfg,view=view,rows=rows,seconds=time.perf_counter()-t))
        doc=school.load(target)
        assert doc["setting"]==cfg and doc["view"]==view and len(doc["rows"])==96
        print(view,len(doc["rows"]),round(doc["seconds"],2),flush=True)


def move(actor,bank,net,hand,path,cfg,key,view):
    folder=path/key/view
    folder.mkdir(parents=True,exist_ok=True)
    reference=school.load(path/(view+".json"))
    assert reference["setting"]==cfg
    receipts=[]
    for j,(d,r) in enumerate(zip(case(view),reference["rows"],strict=True)):
        t=time.perf_counter()
        tag="trial"+str(j)
        p=folder/(tag+".json")
        if not p.exists():
            w=screen(bank,d)
            rgb=w.frame()
            outputs,states,symbols=inspect(actor,{key:net},rgb)
            z=outputs[key]
            assert r["cases"]==sign(d) and r["outputs"][key]==z
            assert r["frame"]==mark(rgb.tobytes()) and r["read"]==matched_read(symbols,d)
            tape,e=ink(hand,z["choice"],w,d["index"])
            assert carry(*states[key])==z["state"]
            parts,result,y=grade(d["layout"],d["contacts"],tape,e["starts"],e["failed"])
            assert w.pen==y.pen and w.down==y.down and w.presses==y.presses and (w.x,w.y)==(y.x,y.y)
            save(folder,tag,tape)
            write(p,dict(**e,setting=cfg,model=key,cases=sign(d),view=view,frame=r["frame"],
                     read=r["read"],state=z["state"],choice=z["choice"],trace=mark(tape.tobytes()),
                     image=mark(w.image.tobytes()),parts=parts,result=result,motion=int(np.any(tape)),
                     contact=int((tape[:,2]>=.65).any()),seconds=time.perf_counter()-t))
        data=school.load(p)
        assert data["setting"]==cfg and data["cases"]==sign(d) and data["model"]==key
        assert data["trace"]==mark(np.load(p.with_suffix(".npy"),allow_pickle=False).tobytes())
        receipts.append(mark(p.read_bytes()))
        if len(receipts)%48==0:
            print(key,view,len(receipts),flush=True)
    write(folder/"complete.json",dict(setting=cfg,receipts=receipts))


@torch.no_grad()
def run(root,family,seed,part="select"):
    school.setup("cpu",school.FIRST+seed)
    assert sign(audit())==school.LOCK
    actor,bank,nets,origin=school.restore(root,family,seed)
    a,b,control,previous=baseline.restored(root,family,seed,"serial")
    assert previous["origin"]==origin["origin"] and np.array_equal(b,bank)
    del a,b
    weights,hand=load(root,seed)
    path=root/("v2switchyard"+family+str(seed))
    path.mkdir(exist_ok=True)
    write(path/"settings.json",identity(family,seed,origin,previous,hand["sha"]))
    cfg=mark((path/"settings.json").read_bytes())
    if part=="select":
        make_choices(actor,bank,nets,control,path,cfg)
    else:
        for key in KEYS:
            if part not in (key,"all"):
                continue
            for view in NEW:
                move(actor,bank,nets[key],Hand(weights,seed),path,cfg,key,view)
    assert school.raw_weights(actor.net.net)==origin["origin"]["language"]["language"]["sha256"]
    assert school.raw_weights(actor.net.reader)==origin["origin"]["hash"]
    assert school.raw_weights(control)==previous["weights"]
    for name,cell in nets.items():
        assert school.raw_weights(cell)==origin["weights"][name]


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=school.FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--part",choices=("select","all",*KEYS),default="select")
    run(**vars(cli.parse_args()))
