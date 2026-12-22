import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from wick import prior,potentials,trials,summary,contact_order,WIDTH,DECAY,PREFIX


def test():
    # Include a question, an empty reply and two unfinished responses.
    v=np.array([[0,1,9,3,2,10,11,10,3,2,9,0,2,12,12],
                [0,2,3,1,9,3,2,11,3,0,0,0,0,0,0]],dtype=int)
    p,n,count=prior(v+8192)
    assert n==4 and count==3 and p[10]==p[11]==.5 and p.sum()==1
    s=np.zeros(WIDTH)
    perm=contact_order()
    assert sorted(perm.tolist())==list(range(WIDTH)) and np.array_equal(perm[:8],np.arange(8))
    seq=[11,100,10,100]*21+[int(perm[100]),100]*31
    log=potentials(seq,p)
    for i,k in enumerate(seq):
        u=perm[k]
        want=np.clip((np.array([s[k]-p[k],s[k],s[u]-p[u]])*64-1.)*.5,0,1)
        assert np.allclose(log[i],want*(i>=PREFIX),rtol=0,atol=1e-14)
        s=DECAY*s
        s[k]+=1/64
    assert potentials([],p).shape==(0,3)
    assert np.array_equal(log[:47],potentials(seq[:47],p))
    raw=[b""]*WIDTH
    raw[12:18]=[b" Ori",b"n",b"'s",b"\xe2\x80",b"\x94",b"blue."]
    ids=[12,13,14,15,16,17]*20
    story=dict(ids=ids,text=b"".join(raw[i] for i in ids).decode())
    z=trials(story,p,raw,"Orin","blue","artist")
    assert z["own_all"]==z["other_all"]==20 and z["own"]==14 and z["item"]==15
    assert z["own_prior"]==14 and z["item_flat"]==15 and not z["job_flat"]
    t=summary([z,z])
    assert t["starts"]==2 and t["own_prior"]==28 and not t["passes"] and not summary([])["passes"]
    print("WICK fixture, prefix independence, UTF-8, scalar and dense parity passed")


if __name__=="__main__":
    test()
