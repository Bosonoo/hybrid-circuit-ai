"""JOINLINE. End-of-line, dropped key and prefix invariants on synthetic files."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinline_run as run
from joinline_run import task,sim


def world(body,append=True,drop=False):
    row=task.ask((0,0,0,0),"own")
    case=sim.scene(row,"read")
    case.update(face=0,delay=2,drop=drop,cancel=False)
    bank=(np.arange(95*16*8).reshape(1,95,16,8)%251).astype(np.uint8)
    return sim.Buffer(bank,case,row["read"],body,None,0,body,append)


# The following coordinates are test inputs to the simulator only.
def tap(scene,xy):
    scene.x,scene.y=xy
    scene.step(np.array([0.,0.,1.]))
    scene.step(np.zeros(3))
    assert not scene.down


def test():
    assert run.LOCK==task.lock(dict(run.parent.practice()))
    assert task.ask((0,0,0,1),"stale")==task.ask((0,0,0,1),"tail")
    assert task.offered("swap","A","B","C")=="C"
    assert task.offered("stale","A","B","C")=="B"
    assert task.offered("own","A","B","C")=="A"
    t="A"*64+"B\n"+"C"*64
    one=world(t,True,True)
    two=world("A completely different page.")
    old=world(t,False)
    assert np.array_equal(one.frame(),two.frame()) and np.array_equal(old.frame(),one.frame())
    for demo in (one,two,old):
        tap(demo,demo.tiles[demo.labels.index(0)])
    assert not np.array_equal(one.frame(),two.frame())
    assert one.text==t and one.row==2 and one.fragment=="C"*64 and one.proof()["edits"]==0
    assert old.row==0 and not old.text and not old.history and not old.fragment
    tap(one,(95,154))
    assert one.focus
    tap(one,one.spots[0])
    assert one.dropped==1 and one.text==t and one.suffix()==""
    char=one.symbol(one.mapping[0])
    tap(one,one.spots[0])
    assert one.text==t and len(one.pending)==1 and one.suffix()==""
    for _ in range(2):
        one.step(np.zeros(3))
    assert one.text==t+char and one.row==3 and one.fragment==char
    assert one.suffix()==char and one.proof()["edits"]==1
    tap(one,one.enter)
    for _ in range(2):
        one.step(np.zeros(3))
    assert one.row==4 and one.fragment=="" and one.suffix()==char+"\n"
    tap(one,one.spots[49])
    assert one.done and one.send==t+char+"\n" and one.proof()["kept"] and one.proof()["edits"]==2
    assert one.proof()["actual"]==sim.checksum(one.send)
    ctrl=world(t)
    tap(ctrl,ctrl.tiles[ctrl.labels.index(1)])
    assert not ctrl.text and ctrl.opened==1 and ctrl.loaded_at<0
    blank=[task.compare(s,{}) for s in task.SITES]
    assert not task.aggregate(blank)["passed"]
    print(run.LOCK,"passed JOINLINE hidden file, caret, wrap, dropped and delayed keys, return and support")


if __name__=="__main__":
    test()
