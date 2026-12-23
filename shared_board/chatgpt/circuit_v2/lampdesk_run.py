"""Local-only LAMPDESK. One package, multi-turn pixels, paired restart."""
from pathlib import Path
from time import monotonic,sleep
from shutil import disk_usage
import gc
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lampdesk_cases as trials
import lampdesk_cell as policy
import broadsheet_run as desk
import bookstand_run as old
import foreshadow_restore as rescued
from foreshadow_restore import w

ARMS=("forecast","persist","renew","reference")


def scripts():
    names=("lampdesk_cell","lampdesk_cases","lampdesk_run","foreshadow_cell","foreshadow_cases",
           "foreshadow_read","foreshadow_train","foreshadow_restore","seafold_wire","seafold_read",
           "book_scan","book_pledge","broadsheet_scores","marquee_cell","linotyper_cell")
    return {**old.scripts(),**desk.scripts(),
            **{k:w.digest(Path(__file__).resolve().parent/(k+".py"))for k in names}}


def room(h):
    start=monotonic()
    while disk_usage(h).free<17*2**30:
        if monotonic()-start>=1200:raise RuntimeError("reserve and resume")
        sleep(10)


def place(h,i,a):return h/("v2lampdesk"+a+str(i))


def keep(path,x):
    if not path.exists():w.write(path,x)
    assert w.read(path)==x


def reference(h,i):
    key=h/("v2bookstand"+policy.LARGE+str(i))
    assert w.read(key/"restore.json")["proof"]==w.read(key/"build.json")["proof"]
    net,pair,record=old.open_only(key)
    return net,pair,record,key


def assemble(h,i,a):
    root=place(h,i,a)
    room(h)
    old_net,pair,record,base=reference(h,i)
    common=dict(seed=i,arm=a,previous=record["policy"],older=w.digest(base/"restore.json"),
                face=record["source"]["eye"]["face"],files=scripts())
    root.mkdir(exist_ok=True)
    if a=="reference":
        result=dict(**common,policy=record["policy"],numbers=record["params"])
    else:
        parent,lesson,src,returned=rescued.paths(h,i)
        u=returned/("author_"+a)
        witnessed=w.read(u/"loaded.json")
        info,_=rescued.train.source(parent,lesson,"cpu")
        net=rescued.examiner.policy(parent,returned,info,"cpu",a)
        assert w.flat(net)==witnessed["identity"]==w.read(u/"exam.json")["proof"]["net"]
        assert witnessed["arm"]==a and witnessed["seed"]==i
        alphabet=(h/"v2books/edition1/alphabet.json").read_bytes()
        assert rescued.receiver.sig(alphabet)==w.ALPHABET
        assert old_net.mask.tolist()==w.read(parent/"queries.json")["legal"]
        live=policy.compose(net,old_net.sensor.control,old_net.hand,old_net.sensor.old,alphabet,old_net.mask)
        del old_net
        gc.collect()
        arrays=policy.encode(live,pair,alphabet,i,a)
        numbers=policy.describe(live,pair)
        assert numbers["writer"]==52912587 and numbers["activity"]==28453 and numbers["spelling"]==witnessed["identity"]
        assert not any(k.startswith(("reader_","timing_"))for k in arrays)
        path=root/"bundle.npz"
        room(h)
        if not path.exists():
            with path.open("xb")as file:np.savez(file,**arrays)
        else:
            with np.load(path,allow_pickle=False)as data:
                assert policy.b.signatures(dict(data))==policy.b.signatures(arrays)
        result=dict(**common,policy=policy.b.sha(path),numbers=numbers,
                weights=w.digest(u/"loaded.json"),bytes=path.stat().st_size,
                data=w.stamp(policy.b.signatures(arrays)))
    keep(root/"port.json",result)
    print("package",a,i,result["policy"],result["numbers"],flush=True)


def retrieve(h,i,a):
    root=place(h,i,a)
    rec=w.read(root/"port.json")
    assert rec["seed"]==i and rec["arm"]==a and scripts()==rec["files"]
    if a=="reference":
        net,pair,record,base=reference(h,i)
        assert record["policy"]==rec["policy"]
        return net,pair,rec
    file=root/"bundle.npz"
    try:policy.load(file,"0"*64)
    except ValueError as e:assert str(e)=="wrong bundle"
    else:raise AssertionError("unverified archive")
    net,pair,seed,arm=policy.load(file,rec["policy"])
    assert (seed,arm)==(i,a) and policy.describe(net,pair)==rec["numbers"]
    return net,pair,rec


def sensor_test(net,pair,exam):
    # The retained permission signal controls only mid-contact interruption.
    # Prove that unrelated ordinary answers cannot change with this signal.
    turns=[net.sensor.encode(x["posts"][0][0])for x in exam[:2]]
    assert all(t is not None for t in turns)
    items=[]
    for t in turns:
        x=desk.fresh(net,t)
        y=desk.fresh(net,t._replace(lag=np.roll(t.lag,1),contacts=np.ones_like(t.contacts)))
        assert x==y
        items.append(x)
    return w.stamp(items)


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
    if a=="reference":ignore="structured"
    else:ignore=sensor_test(net,pair,exam)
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
