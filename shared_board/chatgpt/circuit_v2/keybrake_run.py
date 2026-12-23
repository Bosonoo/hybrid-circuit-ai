"""KEYBRAKE. Frozen replacements inside one simulated policy, with fresh replay."""
from pathlib import Path
from time import monotonic
import sys,os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keybrake_cases as cases
import keepword_run as paired
import outturn_run as desk
from outturn_run import base,w,r,surface,world
from damper_run import methods,basis

ARMS=("original","fingers","notice","paired")


def files():
    return {**desk.scripts(),**paired.files(),**{x:w.digest(Path(__file__).with_name(x+".py"))
                          for x in ("keybrake_cases","keybrake_run")}}


def folder(h,i,arm):
    assert i in (1,2,3)and arm in ARMS
    return h/f"v2keybrake{arm}{i}"


def load(h,i,arm):
    p=base.place(h,i,"linked")
    net,pair,port=base.retrieve(h,i,"linked")
    before=port["numbers"]
    assert before["activity"]==30015 and before["interrupt"]==basis.COUNT==137507
    with np.load(p/"bundle.npz",allow_pickle=False)as z:abc=z["alphabet"].tobytes()
    def signature():
        return base.policy.b.signatures(base.policy.encode(net,pair,abc,i,"linked"))
    first=signature()
    assert w.stamp(first)==port["data"]
    inputs=dict(linked=port["policy"],origin=w.digest(p/"port.json"))
    finger=arm!="original"
    if finger:
        net.hand,inputs["hand"]=desk.obtain(h,i,net.hand)
        assert net.hand.pair.size==4 and sum(v.size for v in net.hand.volts.values())==275
    if arm in ("notice","paired"):
        store="damper"if arm=="notice"else"keepword"
        root=h/f"v2{store}{i}"
        trained=paired.record(root)
        assert trained["files"]==(methods()if store=="damper"else paired.files()) and trained["seed"]==i
        name="rc_"+arm
        inputs.update(teacher=w.digest(root/"replay.json"),fit=trained["runs"][name])
        prog=root/(name+".json")
        assert w.digest(prog)==inputs["fit"]
        fit=w.read(prog)["training"]
        assert fit["start"]==before["interface"]and len(fit["steps"])==512
        w.load_flat(root/(name+".f32"),net.sensor.control,basis.COUNT,fit["trained"])
        assert w.flat(net.sensor.control)==fit["trained"]
    numbers=base.policy.describe(net,pair)
    expect=dict(before,interface=fit["trained"])if arm in ("notice","paired")else before
    assert numbers==expect
    current=signature()
    assert current.keys()==first.keys()
    changed=[k for k in current if first[k]!=current[k]]
    assert bool(changed)==(arm in ("notice","paired")) and all(k.startswith("intake_")for k in changed)
    if finger:
        ext={"placement":net.hand.pair,**{"hand_"+k:v for k,v in net.hand.volts.items()}}
        assert not current.keys()&ext.keys()
        current.update(base.policy.b.signatures(ext))
    receipt=dict(seed=i,arm=arm,inputs=inputs,numbers=numbers,added=279*int(finger),face=port["face"],
                  code=files(),changed=len(changed),policy=w.stamp(current))
    return net,pair,receipt


def compare(h,i,panel,plans):
    root=base.place(h,i,"linked")/panel
    meta=paired.record(root)
    assert meta["files"]==base.scripts()and meta["desk"]==w.stamp(plans)
    assert meta["policy"]==w.read(root.parent/"port.json")["policy"]
    checks={}
    for j in range(12,20):
        name="case%02d"%j
        path=root/(name+".json")
        assert w.digest(path)==meta["records"][name]
        checks[name]=w.stamp(w.read(path)["record"])
    return checks


@torch.inference_mode()
def run(h,i,a,panel,mode):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert mode in ("probe","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=folder(h,i,a)
    start=monotonic()
    base.room(h)
    overlap=cases.check(i)
    plans=cases.plans(panel)
    past=compare(h,i,panel,plans)if panel!="reverse" and a=="original" else {}
    net,pair,port=load(h,i,a)
    atlas,light=surface.atlas(h)
    face=port["face"]
    check=desk.integrity(net,pair,atlas,face,plans[0])
    bypass=desk.sensor_test(net,pair,plans)
    if mode=="probe":
        for j in (12,16):
            v=desk.visit(net,atlas,pair,face,plans[j],None,False)
            assert v==desk.visit(net,atlas,pair,face,plans[j],None,True)
            if past:assert w.stamp(v)==past["case%02d"%j]
            print("recovered",i,a,panel,j,v["held"],v["elapsed"],flush=True)
        return
    rev=mode=="replay"
    path=out/panel
    if not rev:path.mkdir(exist_ok=True,parents=True)
    contract=r.keep(out/"port.json",port,rev or (out/"port.json").exists())
    proof=dict(seed=i,arm=a,panel=panel,code=files(),port=contract,atlas=light,
               integrity=check,sensor=bypass,old=past,lesson_strings=overlap,
               cap=world.LIMIT,idle=world.IDLE,gap=world.GAP,plans=w.stamp(plans),records={})
    ticks=0
    pairs={}
    for j in (reversed(range(12,20))if rev else range(12,20)):
        base.room(h)
        name="case%02d"%j
        frame=path/(name+".npz")
        row=desk.visit(net,atlas,pair,face,plans[j],frame,rev)
        if past:assert w.stamp(row)==past[name]
        seal=row["snapshot"],row["through"][0]["actions"],row["boundary"],row["held"]
        assert pairs.setdefault(j%4,seal)==seal
        item=dict(record=row,seal=w.digest(frame),case=j)
        proof["records"][name]=r.keep(path/(name+".json"),item,rev)
        ticks+=row["elapsed"]
        print("tested",i,a,panel,mode,j,ticks,round(monotonic()-start,2),flush=True)
    assert len(pairs)==4
    if rev:assert w.read(path/"exam.json")["proof"]==proof
    target=path/(mode+".json")
    if target.exists():assert w.read(target)["proof"]==proof
    else:w.write(target,dict(proof=proof,ticks=ticks,seconds=monotonic()-start))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
