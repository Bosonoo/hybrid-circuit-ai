"""Independent data and gate checks for LIMELIGHTR."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelightr_fit as f
from limelightr_fit import task


def test():
    assert task.seal()==f.LOCK
    for mode in task.MODES:
        a=task.train(mode)
        assert len(a)==task.COUNT
        assert a[3456:]==task.base.train()[3456:]
        for k in task.TASKS:
            assert sum(x["task"]==k for x in a[:3456])==864
    for j in range(12):
        bucket=[task.frame("varied",k*8) for k in range(j,216,12)]
        assert set(Counter(bucket).values())=={2}
        assert task.frame("coupled",8*j) in bucket
    for name in task.base.SETS:
        assert task.challenge(name)==task.base.challenge(name)
    frames=task.challenge("longer")
    assert len(frames)==96 and min(len(x["page"].split()) for x in frames)>=22
    assert all(1<=len(x["questions"][k].split())<=32 for x in frames for k in task.TASKS)
    actors={k:dict(name=43,place=40,item=44,ending=48,complete=32) for k in task.HOLD}
    assert f.limits(actors,"new")== (1,0) and f.limits(actors,"known")== (1,1)
    actors["varied"]["complete"]=36
    assert f.limits(actors,"twins")== (1,1)
    actors["varied"]["name"]=40
    assert f.limits(actors,"longer")== (0,0)
    print("LIMELIGHTR",f.LOCK,"matched practice, controls and firm gates")


if __name__=="__main__":
    test()
