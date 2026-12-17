"""Exercise masks, one numerical state and the observation time axis."""
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from drift_cell import Monitor,ARMS,fingerprint
from drift_exam import scene,begin,trial


def verify():
    torch.manual_seed(183241)
    d,frames=scene(574031,"hidden",3)
    for f in "CG":
        eye=Monitor(f).requires_grad_(False)
        st=eye.show(eye.initial(3),d.samples)
        assert sum(t[0].numel()*t.element_size() for t in st)==16497
        point=d.targets[:,0]
        a,visible,b=eye.fields(point,frames[0],d.start)
        p,_,q=eye.fields(point,frames[1],d.start)
        assert visible.all() and torch.equal(b,q) and not torch.equal(a,p)
        st=st._replace(aim=point,stamp=b,confidence=torch.ones(3))
        saved=fingerprint(st)
        for arm in ARMS:
            z=eye.advance(st,frames[1],d.start,arm,False)
            assert not z[-1].any() and not z[-2].any()
            assert fingerprint(st)==saved
        assert eye.advance(st,frames[1],d.start,"detail",True)[-2].all()
        shared=begin(eye,d,"hidden")
        trial(eye,d,frames,shared,"hidden","periodic")
        print(f,"masks, deliberate collision and branch mechanics ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    verify()
