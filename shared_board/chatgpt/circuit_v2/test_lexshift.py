"""Synthetic letter preservation and separation checks without reading any held scores."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lexshift_run as run


def test():
    names=set(run.ACTIVE)
    assert all(x.lower() not in names for x in run.NAMES)
    text=run.task.FRESH[-1]+" had a little dog."
    x,v=run.view(text,"raw")
    for mode in run.WAYS:
        y,b=run.view(text,mode)
        assert np.array_equal(b,v)
        assert np.array_equal(x[1:],y[1:])
    assert not run.view(text,"mask")[0][0,:32].any()
    assert np.array_equal(x[:,:32],run.view(text,"length")[0][:,:32])
    assert np.array_equal(x[:,32:],run.view(text,"word")[0][:,32:])
    assert run.task.check()==run.src.LOCK
    print("LEXSHIFT case and spelling invariants pass")


if __name__=="__main__":
    test()
