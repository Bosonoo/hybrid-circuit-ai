"""BOOKROOM. Rendered tests of the two language changes with the same RC hand.

Simulation only. LAMPDESK's scenes, turn timing, image acquisition, leakage
checks, caps, paired cancellation state, visit scoring and replay are reused.
Each condition has a single locally restorable numerical policy.
"""
from pathlib import Path
from time import monotonic
import gc
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookroom_cell as policy
import lampdesk_run as baseline
from lampdesk_run import w,room,desk,keep,trials,sensor_test,reference
import whetstone_exam as voice
import rattan_exam as bound

ARMS=policy.ARMS


def scripts():
    names=("bookroom_cell","bookroom_run","lampdesk_run","lampdesk_cell","whetstone_cell",
           "whetstone_exam","whetstone_train","whetstone_collect","rattan_exam","rattan_train",
           "rattan_pack","rattan_cell","wickerr_cell","wicker_cell","wicker_cases")
    return {**baseline.scripts(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in names}}


def place(h,i,a):return h/("v2bookroom"+a+str(i))


def assemble(h,i,a):
    root=place(h,i,a)
    room(h)
    old,pair,record,base=reference(h,i)
    arm=voice if a=="live"else bound
    net,book,_,origin=arm.source(h,i,"cpu","cpu",a,"full")
    alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
    assert baseline.rescued.receiver.sig(alphabet)==w.ALPHABET
    assert old.mask.tolist()==book["legal"]
    assert origin["net"]==w.flat(net) and origin["author"]==w.flat(net.writer)
    live=policy.compose(net,old.sensor.control,old.hand,old.sensor.old,alphabet,old.mask)
    del old,book
    gc.collect()
    arrays=policy.encode(live,pair,alphabet,i,a)
    numbers=policy.describe(live,pair)
    assert numbers["spelling"]==origin["net"]and numbers["interaction"]==origin["params"]
    assert not any(k.startswith(("reader_","timing_"))for k in arrays)
    root.mkdir(exist_ok=True)
    path=root/"bundle.npz"
    partial=root/"bundle_pending.npz"
    room(h)
    if not path.exists():
        with partial.open("xb")as test:np.savez(test,**arrays)
        assert not path.exists()
        partial.rename(path)
    signatures=policy.b.signatures(arrays)
    with np.load(path,allow_pickle=False)as data:
        assert signatures==policy.b.signatures(dict(data))
    result=dict(seed=i,arm=a,previous=record["policy"],older=w.digest(base/"restore.json"),
                face=record["source"]["eye"]["face"],files=scripts(),training=origin,
                policy=policy.b.sha(path),numbers=numbers,bytes=path.stat().st_size,data=w.stamp(signatures))
    keep(root/"port.json",result)
    print("assembled",a,i,result["policy"],numbers,flush=True)


def retrieve(h,i,a):
    root=place(h,i,a)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["arm"]==a and scripts()==rec["files"]
    file=root/"bundle.npz"
    try:policy.load(file,"0"*64)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=policy.load(file,rec["policy"])
    assert (seed,arm)==(i,a)and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec


def run_panel(h,i,a,phase,group):
    assert group in trials.SERIES and phase in ("probe","exam","replay")
    room(h)
    start=monotonic()
    source=place(h,i,a)
    root=source/group
    net,pair,record=retrieve(h,i,a)
    exam=trials.panels(group)
    face=record["face"]
    atlas,finger=desk.surface.atlas(h)
    check=desk.integrity(net,pair,atlas,face,exam[0])
    ignore=sensor_test(net,pair,exam)
    info=dict(seed=i,arm=a,panel=group,face=face,policy=record["policy"],origin=w.digest(source/"port.json"),
       atlas=finger,desk=w.stamp(exam),files=scripts(),invariant=check,unaided=ignore,
       cap=desk.world.LIMIT,quiet=desk.world.GAP,idle=desk.world.IDLE,records={})
    if phase=="probe":
        # Small deterministic restart and paired contact in the simulator.
        for idx in (12,16):
            item=desk.visit(net,atlas,pair,face,exam[idx],None,False)
            assert desk.visit(net,atlas,pair,face,exam[idx],None,True)==item
            print("probe",a,i,group,idx,item["elapsed"],item["held"],item["accepted"],flush=True)
        return
    if phase=="exam":root.mkdir(exist_ok=True)
    rev=phase=="replay"
    elapsed={}
    n=0
    for j in (reversed(range(len(exam)))if rev else range(len(exam))):
        room(h)
        t=monotonic()
        label="case%02d"%j
        f=root/(label+".npz")
        out=desk.visit(net,atlas,pair,face,exam[j],f,rev)
        item=dict(record=out,seal=w.digest(f),case=j)
        info["records"][label]=desk.r.keep(root/(label+".json"),item,rev)
        elapsed[label]=monotonic()-t
        n+=out["elapsed"]
        print(a,i,group,phase,j,n,round(monotonic()-start,2),flush=True)
    if rev:assert w.read(root/"exam.json")["proof"]==info
    p=root/(phase+".json")
    if p.exists():assert w.read(p)["proof"]==info
    else:w.write(p,dict(proof=info,seconds=monotonic()-start,cost=elapsed,ticks=n))


@torch.no_grad()
def main(h,i,a,phase,panel):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and not sys.flags.optimize and sys.flags.isolated
    assert i in range(1,4) and a in ARMS
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="assemble":assemble(h,i,a)
    else:run_panel(h,i,a,phase,panel)


if __name__=="__main__":main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
