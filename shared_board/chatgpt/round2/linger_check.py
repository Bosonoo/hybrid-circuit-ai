from pathlib import Path
import hashlib
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cascade_data import BITS,HALF,practice,BATCH
from cascade_fit import feedhash
from cascade_model import make
from linger_data import VERSIONS,sample


def inspect(r,expected):
    n = BATCH
    assert r.x.shape[1:]==(n,27) and len(r.x)==r.end+4
    norm = np.linalg.norm(r.x,axis=2)
    assert ((norm==0) | np.isclose(norm,1.)).all()
    f = r.x[:r.start].transpose(1,0,2)
    trip = f[np.linalg.norm(f,axis=2)>0].reshape(n,3,-1)
    ks = trip[...,:BITS]>0
    assert (ks.sum(2)%2==0).all()
    ask = r.x[r.start:].sum(0)[:,:BITS]>0
    exact = (ks==ask[:,None]).all(-1)
    assert (exact.sum(1)==1).all()
    assert (trip[:,:,BITS:].argmax(-1)[exact]==r.y).all()
    if r.start!=r.end and expected:
        nx = (ks[:,:,:,None]==ks.transpose(0,2,1)[:,None])
        assert (nx[:,:,:HALF].all(2).sum((1,2))==5).all()
        assert (nx[:,:,HALF:].all(2).sum((1,2))==5).all()
    return np.concatenate((r.x[:r.start+1],r.x[r.end:]),axis=0)


def check():
    torch.set_num_threads(1)
    buckets = [set() for _ in VERSIONS]
    for s in (1,2,3):
        h = [hashlib.blake2b(digest_size=12) for _ in VERSIONS]
        for i in range(120):
            trials = [sample(s,i,v) for v in VERSIONS]
            for j,t in enumerate(trials):
                feedhash(h[j],t)
                if t.end!=t.start:
                    buckets[j].add(t.end-t.start-1)
            v = [inspect(t,j>=2) for j,t in enumerate(trials)]
            assert np.array_equal(trials[0].x,practice(s,i).x)
            assert all(np.array_equal(v[a],v[b]) and np.array_equal(trials[a].y,trials[b].y)
                       for a,b in ((0,1),(2,3)))
            assert np.array_equal(trials[0].x[:,:,BITS:],trials[2].x[:,:,BITS:])
            assert trials[0].start==trials[2].start and trials[1].end==trials[3].end
            if i%2==0:
                assert np.array_equal(v[0],v[2])
        print(s,*[x.hexdigest()[:10] for x in h])
    assert buckets==[set(range(m)) for m in (3,7,3,7)]
    for d in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
        for arm in "CFG":
            m = make(arm,1).to(d)
            for v in VERSIONS:
                t = sample(1,101,v)
                x = torch.from_numpy(t.x).to(d)
                loss = torch.nn.functional.cross_entropy(m(x),torch.from_numpy(t.y).to(d))
                m.zero_grad(set_to_none=True)
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            print(d,arm,"finite derivatives",sum(p.numel() for p in m.parameters()))
    print("Checked labels, parity, variable isolation, norm and timing for 120 batches per seed.")


if __name__=="__main__":
    check()
