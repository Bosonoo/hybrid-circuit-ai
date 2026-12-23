"""LINOTYPER. Use the original device and examiner with a new language path."""
import sys
import os
from pathlib import Path
from time import monotonic
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linotype_run import (c,test,r,source,actor,w,room,freeze,Writer,GlyphPort,
                          play,reference)
import linotyper_cell as revision
from penrest_run import load
from foreplan_run import initialise


def setup(h,a,i):
    kit,_,_,proof=initialise(h,a,i)
    clock,reader,current,mask,_=kit
    comp="gru" if a=="bareequalres"else "rc"
    onset,receipt=load(h,i,comp)
    atlas,source_eye,binary,meta=r.inputs_at(h,i)
    sensor=revision.Intake(source_eye,onset)
    joined=revision.Response(reader,current,"selected")
    pair=c.Pair(np.frombuffer(binary,"<f4",129*95).reshape(129,95).copy(),
                np.frombuffer(binary,"<i4",95,129*95*4).copy())
    hand=Writer(h,comp,i,False)
    port=GlyphPort(h/"v2books/edition1/alphabet.json")
    motor=c.Companion(clock.net,joined,sensor,port,hand,mask)
    mods=dict(proof["files"])
    for name in ("penrest_cell","penrest_run","linotyper_cell","linotyper_run",
                 "linotype_cell","linotype_world","linotype_run","marquee_run",
                 "foldoutr_cell","keyway_world","keywayr_cell","keyway_cell","galley_cell","porthole_cell"):
        mods[name]=w.digest(Path(__file__).resolve().parent/(name+".py"))
    info=dict(writer=proof["author"],gate=proof["reader"],hand=hand.proof,
              mask=freeze(mask),origin=proof["origin"],eye=meta,state=proof["state"],
              current=proof["current"],matched=proof["matched"],intent=w.flat(onset),units=3,
              permission=receipt,training=proof["training"],modules=mods)
    return motor,atlas,pair,info


def alternatives(model,atlas,pair,v):
    # These unassisted text comparisons run after the real visit on the same
    # frozen parent and with fresh tensors. Their outputs never enter the visit.
    ref=reference(model,atlas,pair,v)
    item=model.sensor.encode(v[1][-1])
    assert r.signal(item)==ref["eye"]
    data={}
    for mode in revision.MODES:
        op=revision.Response(model.readout.reader,model.readout.current,mode)
        if mode=="selected":
            data[mode]=dict(draft=ref["draft"],invalid=ref["invalid"],last=ref["last"])
            continue
        draft,inv,origin,end=actor.respond(c.One(model.clock.net),op,[item],model.mask)
        assert r.fingerprint(origin)==ref["initial"]
        data[mode]=dict(draft=draft[0],invalid=inv[0],last=r.fingerprint(end))
    ref["paths"]=data
    ref["strength"]=item.lag[-3:].tolist()
    return ref


@torch.inference_mode()
def run(h,a,i,stage):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)and a in source.FAMILIES
    assert not sys.flags.optimize and sys.flags.isolated and stage in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    p=h/("v2linotyper"+a+str(i))
    rev=stage=="replay"
    room.wait_disk(h)
    if stage=="exam":p.mkdir(exist_ok=True)
    author,atlas,pair,params=setup(h,a,i)
    deck=list(test.visits(params["eye"]["face"]))
    assert len(deck)==40
    meta=dict(author=a,seed=i,order=test.digest(deck),trials={},**params)
    total=0
    for t in reversed(range(len(deck)))if rev else range(len(deck)):
        v=deck[t]
        if stage=="sample" and (v[1][2]!=2 or v[1][0]!="common"):continue
        room.wait_disk(h)
        name="trial%02d"%t
        f=p/(name+".npz") if stage!="sample" else None
        tail=play(author,atlas,pair,v,f,rev)
        exam=alternatives(author,atlas,pair,v) if v[2]=="ordinary" else {}
        total+=tail["ticks"]
        if stage=="sample":
            print(a,i,"smoke",tail["ticks"],tail["issue"],tail["seen"],tail["held"],
                  tail["submitted"],round(monotonic()-start,2))
            return
        values=dict(visit=t,receipt=test.digest(v),events=tail,control=exam,snapshot=w.digest(f))
        meta["trials"][name]=r.keep(p/(name+".json"),values,rev)
        if len(meta["trials"])in (1,4,12,20,28,36,40):
            print(a,i,stage,len(meta["trials"]),total,round(monotonic()-start,2),flush=True)
    assert w.flat(author.clock.net)==params["writer"]and w.flat(author.readout.reader)==params["gate"]
    assert w.flat(author.readout.current)==params["current"] and w.flat(author.sensor.control)==params["intent"]
    if rev:assert w.read(p/"exam.json")["proof"]==meta
    path=p/(stage+".json")
    if path.exists():assert w.read(path)["proof"]==meta
    else:w.write(path,dict(proof=meta,seconds=monotonic()-start,ticks=total))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
