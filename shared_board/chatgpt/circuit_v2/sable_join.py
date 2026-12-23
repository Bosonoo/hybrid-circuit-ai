"""Recover the two additional SABLE arms after partial return, seed 2 only."""
from pathlib import Path
import gc
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sable_initial as cpu
import sable_restore as prior
import sable_tail as tail
from sable_restore import receiver,w,unique,raw


def unpack(home,first,next_receipt):
    assert sys.flags.isolated and not sys.flags.optimize
    assert home==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert 0<first<next_receipt<=7
    source,_,src,dest=prior.paths(home,2)
    cfg=prior.prepared(home,2)
    f=src/"receipt.json"
    identity=prior.PINS[1][2]
    assert dest.resolve()==dest and dest.parent==home
    kept=tail.prefix(home,first,source,f,identity)
    for arm,mark in kept.items():
        p=dest/("author_"+arm)
        assert w.digest(p/"replay.json")==mark
        assert w.read(p/"loaded.json")["checked"]==w.digest(p/"exam.json")
    folder=home/("v2workspacesable"+str(next_receipt))
    assert folder.resolve()==folder and w.read(folder/"closed.json")["confirmed"]
    head=w.read(folder/"order.json")["header"]
    assert head["series"]=="sable" and head["seed"]==2
    assert head["study"]==identity and head["addon"]==cfg["addon"]
    assert head["tail"]==w.digest(Path(tail.__file__))and head["retained"]==kept
    assert head["planned"]==list(map(list,tail.REMAINING))
    added={}
    for route in tail.REMAINING:
        arm=receiver.wire.ROUTE[route]
        k=folder/("checked_"+arm+".json")
        if not k.is_file():continue
        added[arm]=receiver.recover(folder,source,f,dest,route)
        assert added[arm]==w.read(k)["proof"] and arm not in kept
    if (folder/"result.json").exists():
        receipt=w.read(folder/"result.json")
        assert receipt["checks"]==added and len(added)==2
        assert receiver.stamp(added)==receipt["proof"]
        unique(dest/"continuation.json",raw(receipt))
    assert added
    for arm in added:
        cpu.restore(home,2,arm)
        gc.collect()
    print("earlier",len(kept),"additional",len(added))


if __name__=="__main__":
    unpack(Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3]))
