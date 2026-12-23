"""Reassemble only validated numeric tables and reload the writer locally.

Supply the private root, lesson seed and the sequence number of this local
receipt folder. There are no provider calls, tar extractions or executable
objects to load. The public file contains no rental or compute host identities.
"""
import gc
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import plotline_receive as receiver
import plotline_read as examiner
import plotline_train as train
from plotline_train import w
from chapbook_data import unique,raw

# allowlisted common parent archive, teaching archive and receipt
from plotline_pack import PARENTS


def paths(root,i):
    tag=str(i)
    return tuple(root/(stem+tag)for stem in
          ("v2seafoldcourse","v2plotline","v2plotlinesource","v2plotlinereturn"))


def prepared(root,i):
    assert i in range(1,4)
    parent,teach,src,dest=paths(root,i)
    p=src/"receipt.json"
    mark=PARENTS[i-1][0]
    identity=w.digest(p)
    lesson=w.read(p)["addon"]
    # Recheck against the independent pre-binding receipt, when present.
    sealed=[v for v in root.glob("v2workspaceplotline*/order.json")
              if w.read(v)["header"]["seed"]==i and (v.parent/"result.json").exists()]
    assert len(sealed)<=1
    if sealed:
        order=w.read(sealed[0])["header"]
        assert order["addon"]==lesson and order["study"]==identity and order["packet"]==mark
    assert w.digest(parent.with_suffix(".tar"))==mark
    cfg=receiver.extra(src/"lesson.tar",p,identity,mark,i)
    assert cfg["addon"]==lesson
    assert cfg["return_program"]==w.digest(Path(receiver.wire.__file__))
    assert cfg["base"]==w.digest(parent/"manifest.json")
    for name,h in cfg["files"].items():
        folder=teach if name in receiver.PAYLOAD else Path(__file__).resolve().parent
        assert w.digest(folder/name)==h
    return cfg


def unseal(root,i,k):
    assert i in range(1,4) and k in range(1,5)
    parent,teach,src,dest=paths(root,i)
    cfg=prepared(root,i)
    folder=root/("v2workspaceplotline"+str(k))
    assert folder.resolve()==folder and root==root.resolve()
    assert w.read(folder/"closed.json")["confirmed"]
    header=w.read(folder/"order.json")["header"]
    assert header["series"]=="plotline" and header["seed"]==i
    assert header["study"]==w.digest(src/"receipt.json") and header["addon"]==cfg["addon"]
    assert dest==dest.resolve() and dest.parent==root
    dest.mkdir(exist_ok=True)
    for name in ("deck.json","letter.f32","linked.f32","pooled.f32","contacts.json"):
        target=dest/name
        assert target==target.resolve()
        assert unique(target,(teach/name).read_bytes())==cfg["files"][name]
    successful={}
    for route,arm in receiver.wire.ROUTE.items():
        key=folder/("checked_"+arm+".json")
        if not key.is_file():continue
        mark=receiver.recover(folder,parent,src/"receipt.json",dest,route)
        assert mark==w.read(key)["proof"]
        successful[arm]=mark
        print(i,arm,mark,flush=True)
    if (folder/"result.json").exists():
        receipt=w.read(folder/"result.json")
        assert len(successful)==4 and receipt["checks"]==successful
        assert receiver.stamp(successful)==receipt["proof"]
        # Save elapsed wall times, lengths and cryptographic digests only.
        unique(dest/"transport.json",raw(receipt))
    return successful


@torch.no_grad()
def restore(root,i,arm):
    parent,teach,src,dest=paths(root,i)
    assert arm in examiner.STATES
    info,_=train.source(parent,teach,"cpu")
    model=examiner.policy(parent,dest,info,"cpu",arm)
    p=dest/("author_"+arm)
    proof=w.read(p/"exam.json")["proof"]
    assert proof==w.read(p/"replay.json")["proof"]
    assert proof["net"]==w.flat(model)
    # A small independent machine check. Floating trajectories need not match
    # across different kernels. Record each mismatch, never replace the GPU exam.
    clock=examiner.Clock(model,"cpu")
    book=w.read(parent/"queries.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    sample=w.read(p/"retained_0_0.json")
    lines=book["retained"][0][:12]
    straight,_=examiner.answer(clock,mask,lines,None)
    again,_=examiner.answer(clock,mask,lines,None)
    assert straight==again
    def clean(seq):return [v for v in seq if v>=0]
    q=[int(clean(a)==clean(b)) for a,b in zip(straight["ids"],sample["0"]["ids"],strict=True)]
    witness=dict(seed=i,arm=arm,identity=w.flat(model),checked=w.digest(p/"exam.json"),
                 sample=w.stamp(straight),ticks=clock.ticks,equal=q,n=len(q))
    unique(p/"loaded.json",raw(witness))
    print("restored",i,arm,sum(q),"/",len(q),flush=True)


def verify(root,i,k):
    assert sys.flags.isolated and not sys.flags.optimize
    completed=unseal(root,i,k)
    for arm in completed:
        restore(root,i,arm)
        gc.collect()


if __name__=="__main__":
    verify(Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3]))
