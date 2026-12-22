"""INKSTOP. Check that the trained signed release is the only switch."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inkstop_run import c,protocol,ARMS
from inset_cell import Inset,Reading
from turnpage_cell import Return


def test_stop():
    net=Inset()
    field=Return(net)
    active=torch.ones(4,dtype=torch.bool)
    active[-1]=False
    s=net.initial(4)
    value=torch.zeros(4,10,16)
    value[:3,0]=net.alphabet[38]
    value[:3,1]=net.alphabet[3]
    z=torch.tensor([1.,0.,-1.,-1.])
    x=Reading(value,None,z,z,active.float())
    y=(s,x,active)
    inp=(torch.zeros(4,4096),(),None)
    assert c.free(x,"elect").tolist()==[True,False,False,True]
    assert c.free(x,"reverse").tolist()==[False,True,True,True]
    a,b=c.deliver(field,inp,y,"elect")
    assert a[:3].argmax(-1).tolist()==[38]*3
    assert torch.equal(a[-1],inp[0][-1])
    assert torch.equal(b[0][0],s.flatten(1))
    assert not b[0][1][0,16:].any() and b[0][1][1,16:].any()
    assert not b[0][1][-1].any()
    assert len(set(ARMS))==7


if __name__=="__main__":
    test_stop()
    print("INKSTOP",protocol())
