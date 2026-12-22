"""The spelling contact has no access to action or role labels."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glanceback_build as g
from glanceback_cell import accept
from inset_cell import ROWS,TOTAL


def test():
    assert g.u.c.lock()==g.u.LOCK
    rows=g.practice()
    assert len(dict(rows))==len(rows) and set(dict(rows).values())=={0,1,2}
    assert not set(dict(rows)).intersection(g.task.LATER.values())
    assert accept(torch.tensor([.31,.35,.34]))==0
    assert accept(torch.tensor([.12,.24,.64]))==2
    assert accept(torch.tensor([.06,.88,.06]))==1
    assert ROWS*TOTAL==6144
    print("GLANCEBACK calibration cases",len(rows),g.signature(rows))


if __name__=="__main__":
    test()
