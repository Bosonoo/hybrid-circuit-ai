"""Restore only the missing fourth comparison from an independently closed attempt."""
from pathlib import Path
import sys
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_restore import receiver,w,paths,prepared,raw,restore,unique,PINS
from foreshadow_single import SINGLE,BEFORE


def verify(root,k):
    assert sys.flags.isolated and not sys.flags.optimize
    assert k in range(4,8) and root==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    parent,teach,src,dest=paths(root,2)
    cfg=prepared(root,2)
    folder=root/("v2workspaceforeshadow"+str(k))
    assert folder.resolve()==folder and dest.resolve()==dest and root==root.resolve()
    assert w.read(folder/"closed.json")["confirmed"]
    header=w.read(folder/"order.json")["header"]
    assert header["series"]=="foreshadow" and header["seed"]==2
    assert header["study"]==PINS[1][2] and header["addon"]==cfg["addon"]
    assert header["planned"]==[list(SINGLE)]
    previous=root/"v2workspaceforeshadow2"
    assert w.read(previous/"closed.json")["confirmed"] and not(previous/"result.json").exists()
    assert w.read(previous/"failure_event_renew_fit.json")["exit"]==255
    earlier={}
    for a in BEFORE:
        p=dest/("author_"+a)
        assert w.digest(p/"replay.json")==w.read(previous/("checked_"+a+".json"))["proof"]
        assert w.read(p/"loaded.json")["checked"]==w.digest(p/"exam.json")
        earlier[a]=w.digest(p/"loaded.json")
    assert not(previous/"checked_renew.json").exists()
    assert not any((folder/("checked_"+a+".json")).exists()for a in BEFORE)
    mark=receiver.recover(folder,parent,src/"receipt.json",dest,SINGLE)
    assert mark==w.read(folder/"checked_renew.json")["proof"]
    last=w.read(folder/"result.json")
    assert last["checks"]=={"renew":mark} and receiver.stamp(last["checks"])==last["proof"]
    assert set(last["phases"])=={"renew_"+s for s in ("pre","fit","exam","replay")}
    restore(root,2,"renew")
    for a in BEFORE:assert w.digest(dest/("author_"+a)/"loaded.json")==earlier[a]
    for k in ("parent","original","immutable","course","input","files"):
        assert len({w.stamp(w.read(dest/("author_"+a)/"fit.json")["method"][k])for a in ("persist","forecast","renew")})==1
    unique(dest/"supplement.json",raw(dict(earlier=earlier,receipt=last)))
    print("Verified the fourth comparison with the same course, parent, start and code",flush=True)


if __name__=="__main__":verify(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
