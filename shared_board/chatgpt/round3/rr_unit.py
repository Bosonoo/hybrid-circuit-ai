"""R3RETEACHR. Verify the write and rescue rules on artificial currents."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rr_cell import nested,evict,Relearn,ROWS,SITE
from rt_cell import Relearn as Original
from rt_unit import unit
from rt_world import scene
from lex_cell import TAGS,numeric,message
from rt_exam import present


def checks():
    a=torch.tensor([[31,42,0,0]])
    b=torch.tensor([[[32,42,0,0],[31,0,0,0],[42,31,35,0],[0,0,0,0]]])
    assert nested(a,a.ne(0),b,b.ne(0)).tolist()==[[False,True,True,False]]
    q=torch.zeros(3,ROWS)
    q[1,-2:]=.2
    q[2]=1.
    q[2,2]=.3
    assert evict(q).tolist()==[15,13,2]
    d=scene(4493,"carrier",4)
    for name in TAGS[:2]:
        a,b=Original(name),Relearn(name,"prior")
        st=a.observe(d.w.intro)
        for i in range(8):
            p=message(d.extras,i)
            t=present(a,st,p,d.film[:,i])
            other=present(b,st,p,d.film[:,i])
            assert all(torch.equal(x,y) for x,y in zip(numeric(t),numeric(other),strict=True))
            assert not other.lessons[:,:,SITE].any()
            st=t
        print(name,"old write reproduced")


if __name__=="__main__":
    torch.set_num_threads(1)
    unit()
    checks()
