"""A blank contact stays ambiguous. Source selection cannot supply a missing answer."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotread_run as r
from duplex_cell import Filter


def checks():
    torch.manual_seed(135)
    torch.set_num_threads(1)
    assert r.task.lock(dict(r.parent.practice()))==r.LOCK
    net=Filter()
    blank=net.initial(1)
    query=torch.zeros(1,32,72)
    query[0,0,-1]=1.
    assert not r.probe(net,blank,query)[0]["clear"]
    bank=blank.clone()
    bank[0,2,r.KEY:r.KEY+32]=net.alphabet[[755,3]].flatten()
    bank[0,16,r.KEY:r.KEY+32]=net.alphabet[[182,3]].flatten()
    z=r.inventory(net,bank)
    assert z[2]==[755,3] and z[16]==[182,3]
    x,ax=r.probe(net,r.restriction(bank,1),query)
    y,ay=r.probe(net,r.restriction(bank,2),query)
    assert ax==z[2] and ay==z[16] and x["clear"] and y["clear"]
    assert x["page"]==y["request"]==0. and r.inventory(net,bank)==z
    assert torch.equal(r.restriction(bank,0),bank)
    assert not r.probe(net,bank,query)[0]["clear"]
    print("Untouched sources, free stop, source exchange and zero current checks passed")


if __name__=="__main__":
    with torch.no_grad():
        checks()
