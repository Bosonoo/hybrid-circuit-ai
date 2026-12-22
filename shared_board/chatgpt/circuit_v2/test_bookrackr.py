from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookrackr_cases as t
import bookrackr_cell as v
import bookrack_cell as old


def tests():
    print("BOOKRACKR",t.lock())
    a=[(9,11),(28,),(331,),(272,)]
    rows=[a,a[::-1],[]]
    assert np.allclose(*v.cues(rows[:2],False))
    assert not np.allclose(*v.cues(rows[:2],True))
    assert np.array_equal(v.cues(rows,True)[:,:4096],old.cues(rows,.76)[:,:4096])
    w=np.random.default_rng(t.SEED).standard_normal((v.WIDTH,3))
    for m in t.FITS:
        _,y=v.policy(rows,{m:w},m)
        assert abs(y-v.cues(rows,m!="uniform")@w).max()<1.e-10
    for d in (1,2,3):
        assert v.binding(123,879,d,False)==v.binding(879,123,d,False)
    print("BOOKRACKR checked disjoint forms, direction, sparse votes and parameters")


if __name__=="__main__":
    tests()
