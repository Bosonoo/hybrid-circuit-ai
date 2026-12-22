from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrack_cases as c
import bookrack_cell as x


def tests():
    print("BOOKRACK",c.lock())
    shapes=[[(91,),(1011,12),(81,)],[(81,),(1011,12),(91,)],[(90,733)],[]]
    # Use artificial weights to check mathematical equivalence, no fitting in this test.
    w=np.random.default_rng(7).standard_normal((x.WIDTH,3))
    for m in c.FITS:
        k=1. if m=="uniform" else x.DECAY
        scores=x.cues(shapes,k)
        assert np.array_equal(scores[0],scores[1])==(k==1.)
        _,v=x.policy(shapes,{m:w},m)
        assert np.max(abs(v-scores@w))<1.e-10
        assert x.policy(shapes,{m:w*0.},m)[0]==[c.WAIT]*4
    pages=c.content()
    assert len(set(z[r] for y in pages for z in y for r in c.ROLES))==144
    assert all(len(z["page"].split())<=8 for y in pages for z in y)
    assert len(c.outside())==36
    print("BOOKRACK charge, ties, counterbalancing and split checks passed")


if __name__=="__main__":
    tests()
