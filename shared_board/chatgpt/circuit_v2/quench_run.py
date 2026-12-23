"""QUENCH. Controlled intake replacement on the existing OUTTURN desk.

The checkpoint is encoded as one frozen bundle with a replacement for its
input array group. Reconstruct before the first tick. No parallel live model.
"""
from pathlib import Path
from time import monotonic
import sys
import os
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import outturn_run as previous
from outturn_run import (base,circuit,world,surface,trials,integrity,sensor_test,visit,w,r)
import damper_run as learned

ARMS=("drill","notice")


def scripts():
    return {**previous.scripts(),**learned.methods(),
            "quench_run":w.digest(Path(__file__))}


def place(h,i,a):
    assert a in ARMS and i in (1,2,3)
    return h/("v2quench"+a+str(i))


def earlier(h,i,panel):
    root=previous.place(h,i,"live")/panel
    info=w.read(root/"exam.json")["proof"]
    assert info==w.read(root/"replay.json")["proof"]and info["files"]==previous.scripts()
    assert info["seed"]==i and info["panel"]==panel
    results=[]
    for j in range(12,20):
        name="case%02d"%j
        f=root/(name+".json")
        assert w.digest(f)==info["records"][name]
        item=w.read(f)
        assert item["seal"]==w.digest(root/(name+".npz"))
        results.append(item["record"])
    return results,w.digest(root/"replay.json"),info


def replace(h,i,arm):
    assert arm in ARMS
    net,pair,receipt=previous.retrieve(h,i,"live")
    source=h/f"v2damper{i}"
    parent=w.read(source/"replay.json")["proof"]
    assert parent==w.read(source/"exam.json")["proof"]
    assert parent["files"]==learned.methods()and parent["seed"]==i
    key="rc_"+arm
    fit=w.read(source/(key+".json"))
    assert parent["runs"][key]==w.digest(source/(key+".json"))
    training=fit["training"]
    patch=source/(key+".f32")
    assert training["trained"]==w.digest(patch)and len(training["steps"])==512
    assert receipt["numbers"]["interface"]==training["start"]
    original=previous.place(h,i,"live")/"bundle.npz"
    with np.load(original,allow_pickle=False)as z:alphabet=z["alphabet"].tobytes()
    def seal():
        return circuit.b.signatures(circuit.encode(net,pair,alphabet,i,"live"))
    before=seal()
    assert w.stamp(before)==receipt["data"]
    w.load_flat(patch,net.sensor.control,learned.basis.COUNT,training["trained"])
    assert w.flat(net.sensor.control)==training["trained"]
    after=seal()
    assert set(before)==set(after)
    changed=[k for k in after if before[k]!=after[k]]
    assert changed and all(s.startswith("intake_")for s in changed)
    numbers=circuit.describe(net,pair)
    assert numbers==dict(receipt["numbers"],interface=training["trained"])
    assert numbers["interrupt"]==137507 and numbers["activity"]==28581
    marks=dict(seed=i,arm=arm,face=receipt["face"],previous=receipt["policy"],
          origin=w.digest(original.with_name("port.json")),training=w.digest(source/"replay.json"),
          adjustment=parent["runs"][key],files=scripts(),base=receipt["data"],
          policy=w.stamp(after),numbers=numbers,changed=len(changed))
    return net,pair,marks


def same_start(actual,earlier):
    assert actual["identity"]==earlier["identity"]and actual["held"]==earlier["held"]
    assert actual["boundary"]==earlier["boundary"]
    # A numerically different unused intake is logged on the regular post.
    # Check every device event, answer and previous state, removing only
    # those three unused outputs and the corresponding intake fingerprint.
    def obs(v):return {k:x for k,x in v["through"][0].items()if k not in ("heard","votes")}
    assert obs(actual)==obs(earlier)
    return w.stamp(obs(actual))


@torch.inference_mode()
def exercise(h,i,arm,mode,panel):
    assert panel in trials.SERIES and mode in ("probe","exam","replay")
    base.room(h)
    start=monotonic()
    folder=place(h,i,arm)
    path=folder/panel
    net,pair,bundle=replace(h,i,arm)
    past,previous_exam,old=earlier(h,i,panel)
    plans=trials.panels(panel)
    assert old["policy"]==bundle["previous"]and old["desk"]==w.stamp(plans)
    assert len(plans)==20 and all(q["task"]=="contact"for q in plans[12:])
    atlas,proof=surface.atlas(h)
    face=bundle["face"]
    assert old["face"]==face and proof==old["atlas"]
    check=integrity(net,pair,atlas,face,plans[0])
    bypass=sensor_test(net,pair,plans)
    assert bypass==old["unaided"]
    if mode=="probe":
        for idx in (12,16):
            v=visit(net,atlas,pair,face,plans[idx],None,False)
            same_start(v,past[idx-12])
            assert v==visit(net,atlas,pair,face,plans[idx],None,True)
            print("probe",arm,i,panel,idx,v["boundary"],v["held"],flush=True)
        return
    if mode=="exam":path.mkdir(parents=True,exist_ok=True)
    port=r.keep(folder/"port.json",bundle,mode=="replay"or (folder/"port.json").exists())
    meta=dict(seed=i,arm=arm,panel=panel,face=face,policy=bundle["policy"],
              prior=previous_exam,origin=port,atlas=proof,desk=old["desk"],files=scripts(),
              invariant=check,unaided=bypass,cap=world.LIMIT,quiet=world.GAP,idle=world.IDLE,records={})
    rev=mode=="replay"
    times={}
    frames=0
    for j in (reversed(range(12,20))if rev else range(12,20)):
        base.room(h)
        now=monotonic()
        name="case%02d"%j
        f=path/(name+".npz")
        result=visit(net,atlas,pair,face,plans[j],f,rev)
        start_hash=same_start(result,past[j-12])
        item=dict(record=result,seal=w.digest(f),case=j,prefix=start_hash)
        meta["records"][name]=r.keep(path/(name+".json"),item,rev)
        times[name]=monotonic()-now
        frames+=result["elapsed"]
        print(i,arm,panel,mode,j,frames,round(monotonic()-start,1),flush=True)
    if rev:assert w.read(path/"exam.json")["proof"]==meta
    artifact=path/(mode+".json")
    if artifact.exists():assert w.read(artifact)["proof"]==meta
    else:w.write(artifact,dict(proof=meta,seconds=monotonic()-start,cost=times,ticks=frames))


if __name__=="__main__":
    h=Path(sys.argv[1]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    exercise(h,int(sys.argv[2]),*sys.argv[3:])
