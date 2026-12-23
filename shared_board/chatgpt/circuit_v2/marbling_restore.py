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
import marbling_receive as receiver
import marbling_read as examiner
import marbling_train as train
from marbling_train import w
from marbling_data import unique,raw

# allowlisted common parent archive, teaching archive and receipt
PINS=[["b446c25641979c39c0002f920ad698ec4966544da5fca3b8875189fc59a764be","a25f0ed7a3d5633f55c0b6d5e42a5cf04dd37785d29ddd70ec80a54fd85ee50e","af5e1d228cf7d3675a6f75efba56072005e0c229840cd30400e570b06d4baa41"],["731b5155a35a1cc929c06715253b8a571a1a4de9b6d206da2fb6f9b1065a2b74","8415cbbd428be16084f70808825ff83e9e54333ec2108036ea794475e7cd5eda","c9c88ab07f00af39418af46ce1d2ed01b81fa7af657e881e6c74e77d91ee6e0b"],["5719ae5bf42392bdb6fc6cadc58cb82b1d753aabd2bcb6a5685ca89fd6300983","ad69c72f20754bc6ec6c2c9a8cd2d7f7b1c66b91aab05b08afd7797eccec06fd","464ff4c8d5ece198927c78e9a3aa8fd816664207af59db5f5934f2ada901dc36"]]


def paths(root,i):
    tag=str(i)
    return tuple(root/(stem+tag)for stem in
          ("v2seafoldcourse","v2marbling","v2marblingsource","v2marblingreturn"))


def prepared(root,i):
    assert i in range(1,4)
    parent,teach,src,dest=paths(root,i)
    p=src/"receipt.json"
    mark,lesson,identity=PINS[i-1]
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
    assert i in range(1,4) and k in range(1,8)
    parent,teach,src,dest=paths(root,i)
    cfg=prepared(root,i)
    folder=root/("v2workspacemarbling"+str(k))
    assert folder.resolve()==folder and root==root.resolve()
    assert w.read(folder/"closed.json")["confirmed"]
    header=w.read(folder/"order.json")["header"]
    assert header["series"]=="marbling" and header["seed"]==i
    assert header["study"]==PINS[i-1][2] and header["addon"]==cfg["addon"]
    assert dest==dest.resolve() and dest.parent==root
    dest.mkdir(exist_ok=True)
    unique(dest/"deck.json",(teach/"deck.json").read_bytes())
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
