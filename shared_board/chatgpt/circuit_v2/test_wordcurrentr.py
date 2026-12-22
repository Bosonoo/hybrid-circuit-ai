"""Verify the matched plain update and a teacher-free test on both model families."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrentr_cell as cell
from wordcurrentr_cell import task,prior,first,act
from wordcurrentr_run import LOCK


def test():
    prior.old.old.configure()
    seal=task.design()
    print(seal,flush=True)
    assert len(task.scenarios("return"))==256
    for i in (1,2,3):
        g=np.random.default_rng(task.SALT+i)
        for step,(rows,mask) in enumerate(task.parent.episodes(i),1):
            teacher=task.teacher(rows,g)
            assert all(a.shown==b.shown and a.target==b.target for a,b in zip(rows,teacher,strict=True))
        assert step==600
    for k in ("circuit","gru"):
        torch.manual_seed(621)
        parent=cell.body.Cell(k).eval().requires_grad_(False)
        previous,_,_=first.learned(parent,"word",1,steps=3)
        arms={k:cell.learned(parent,k,1,steps=3) for k in ("plain","sham","paired")}
        assert all(torch.equal(x,y) for x,y in zip(previous.parameters(),arms["plain"][0].parameters(),strict=True))
        assert len({(a[2][0]["teacher"],a[2][0]["seen"]) for a in arms.values()})==1
        assert not torch.equal(arms["sham"][0].add,arms["paired"][0].add)
        rows=task.scenarios("return")[:16]
        forged=[task.replace(t,target=t.target[::-1],twin="Peer",shown="Error") for t in rows]
        for net,*_ in arms.values():
            left=act(net,rows,"return","normal")
            right=act(net,forged,"return","normal")
            assert left[:2]==right[:2] and torch.equal(left[2],right[2]) and torch.equal(left[3],right[3])
    assert seal==LOCK
    print("All practice pairs and plain updates verified. Held query and state invariant under label changes.")


if __name__=="__main__":
    test()
