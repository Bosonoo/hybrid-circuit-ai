"""Require identical choices at fit and in the acting question branch."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrackr_play as r


def test_routes():
    assert r.cell is r.fit.cell
    assert r.cell.__name__=="bookrackr_cell"
    assert r.previous.cell is not r.cell
    assert r.CHUNKS[:4]==("test0","test1","extra0","extra1")
    assert r.t.lock()==r.revision.old.lock()
    assert r.t.lock()!=r.revision.lock()


if __name__=="__main__":
    test_routes()
    print("BOOKRACKR calibrated policy binding checked")
