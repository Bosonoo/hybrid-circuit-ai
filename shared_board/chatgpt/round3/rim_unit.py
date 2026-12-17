"""Spatial and timing checks without trained weights."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rim_cell import Surface,MINIMUM,SIZES,fingerprint
from rim_world import practice
from rim_exam import movie


def check():
    torch.manual_seed(102377)
    for family in "CG":
        m=Surface(family)
        assert sum(p.numel() for p in m.parameters())==1313
        frame=torch.full((2,128,128),.5)
        frame[0,54:58,50:54]=.82
        frame[1,54:58,50:54]=.18
        pos=torch.full((2,2),90.)
        centre=torch.tensor([52,56]).view(1,1,2).expand(2,1,2)
        exists=torch.ones(2,1,dtype=torch.bool)
        for scale in sorted(set(SIZES)):
            x,p,legal=m.local(frame,pos,centre,exists,scale)
            co=(p==torch.tensor([51.5,55.5])).all(-1)
            assert legal[co].all() and co.sum()==2
            axes=x[co]
            assert torch.allclose(axes[0],-axes[1])
            assert (axes[0,:8]>.5).all()
            assert not m.local(frame,pos,centre,~exists,scale)[2].any()
        m.sensor(x[legal]).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters())
        first=m.initial(2)
        a=m.attend(frame,pos,first,True,False)[0]
        assert not a.recent.any()
        b=m.attend(frame,pos,first,True)[0]
        assert b.recent.any() and not first.recent.any()
        assert fingerprint(b)==fingerprint(m.attend(frame,pos,first,True)[0])
        assert sum(p[0].numel()*p.element_size() for p in b)==16397
        assert movie(m,"retry","grey",4,35,111823)["recovered"]
        print(family,"receptive field, gradient, state, replay ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
