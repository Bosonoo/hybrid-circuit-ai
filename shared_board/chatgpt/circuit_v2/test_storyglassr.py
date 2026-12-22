"""STORYGLASSR. Fixed plates, zero evidence, and equivalent online choice."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglassr_cases as task
from storyglassr_cases import contact


def test():
    print(task.lock())
    q=["one blue","one blue","red","red"]
    gain=np.array([1.,1.,-1.,-1.])
    table=contact.learn(q,gain,1)
    assert contact.words("ONE blue!")==contact.words("blue? one, One.")
    prev=[dict(choose=c,agreement=.8) for c in (1,-1,1,1)]
    d=contact.accept(["blue","blue","red","green"],table,prev)
    assert [int(v["choose"]>0.) for v in d]==[1,0,0,0]
    assert d[-1]["request"]==0.
    assert np.array_equal(contact.current(["blue one"],table["vocab"]),
                          contact.current(["ONE blue blue"],table["vocab"]))
    assert all(x["choose"]==c for x,c in zip(prev,(1,-1,1,1),strict=True))
    assert not contact.words(task.FRESH["next"]).intersection({"read","name","file","check"})


if __name__=="__main__":
    test()
