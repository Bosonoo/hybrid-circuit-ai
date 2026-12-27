"""Check the examiner on a constructed circle, a relabelling and a flat code."""
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spokes_run as s
from spokes_run import torch,c
from test_spokes_public import count


def check():
    perm,groups=s.geometry()
    n=23
    deck=c.deck()
    rng=s.random.Random(c.SALT)
    names=rng.sample(range(n),n)
    base=torch.tensor([names.index(x)for x in range(n)],dtype=torch.double)
    radians=base*(2*math.pi/n)
    symbols=torch.zeros((n,32),dtype=torch.double)
    symbols[:,0]=radians.sin()
    symbols[:,1]=radians.cos()
    h=s.distance(symbols)
    known=s.structure(h,groups[0],perm)
    assert known[0]==1000000 and known[2]<500000
    a,b=(torch.tensor(rows).T for rows in deck[:2])
    pairs=(*a,b[0],b[1])
    active=s.profile(h,pairs)
    assert count(active)==115
    off=s.distance(torch.eye(n,32))
    assert s.structure(off,groups[0],perm)==[0,0,0]
    assert s.profile(off,pairs)==c.code([23]*115)
    # Permute both question and practice symbols with no change to the geometry.
    p=perm[11]
    relabelled=s.profile(h[p.argsort()[:,None],p.argsort()[None]],(p[a[0]],a[1],p[a[2]],p[b[0]],b[1]))
    assert relabelled==c.code(p[b[2]].tolist())
    scrambled=s.profile(h[p[:,None],p[None,:]],pairs)
    print("SPOKES fixture",known,count(active),count(scrambled),"consistent relabelling and flat ties OK")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    check()
