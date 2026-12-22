"""PAPERKEY. Numeric, deniability and isolation checks. No trained writer needed."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paperkey_build as study
from paperkey_build import cell
from inset_cell import Inset,ascii_light,Pins


class Port:
    def encode(self,text):
        return (text+8).tolist()


def fixture():
    torch.manual_seed(15119)
    torch.set_num_threads(1)
    eye=Pins(torch.randn(4096,48),Port())
    field=Inset()
    raw=ascii_light("Omega put down a pencil.")
    signal,charges=cell.optics(eye,field.alphabet,raw)
    assert charges.shape==(1,16,232)
    assert cell.local.letters(charges[0,0,:72].numpy())=="Omega"
    assert torch.equal(charges[0,0,72:].reshape(10,-1)[0],field.alphabet[ord("O")-32+8])
    for arch in ("circuit","gru"):
        n=cell.local.Cell(arch)
        earlier=cell.begin()
        s=cell.pulse(n)
        d,u=cell.unpack(earlier,n)
        assert torch.equal(earlier,d) and all(torch.equal(a,b) for a,b in zip(s,u))
        shadow,p,v=n.tick(signal,charges,cell.local.OWNER,s)
        both=cell.pack(earlier,shadow)
        d,u=cell.unpack(both,n)
        assert torch.equal(earlier,d) and all(torch.equal(a,b) for a,b in zip(shadow,u))
        assert not torch.any(v) and not torch.any(s.values)
        copied=charges.clone()
        copied[...,72:]*=-1.
        alt,p1,v1=n.tick(signal,copied,cell.local.OWNER,s)
        assert torch.equal(p,p1) and torch.equal(v,v1)
        assert torch.equal(alt.values[:,:,:72],shadow.values[:,:,:72])
        assert torch.equal(alt.values[:,:,72:],-shadow.values[:,:,72:])
        x=torch.zeros(1,6)
        yes={"joint":torch.ones(21,dtype=torch.float64)}
        for j in range(6):
            x.zero_()
            x[0,j]=1.
            assert cell.route(x,v,False,yes,False)[:3]==(False,False,False)
            assert cell.route(x,v,True,yes,False)[:3]==(j!=0,j==1,j>1)
            assert cell.route(x,v,True,yes,True)[:3]==(j!=0,j==1,False)
    print("PAPERKEY",study.check(),len(study.practice()),cell.EARLIER,cell.COLS)


if __name__=="__main__":
    with torch.no_grad():
        fixture()
