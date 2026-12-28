"""STANZA. Check orientation, span, counterfactual input isolation and initial equality."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stanza_cell import context,Edit,Cross,ARMS,torch
import stanza_fit as fit


def check():
    torch.manual_seed(1339)
    v=torch.zeros(1,8,96)
    v[0,[0,2,5],63]=1.
    valid=torch.tensor([[True]*7+[False]])
    x=torch.arange(8).float()[None,:,None].repeat(1,1,32)
    t=context(v,x,valid)
    assert not t[:,0,:16].any()and not t[:,5,16:].any()and not t[:,7].any()
    assert (t[:,2:5,:16]==.5*(1.-.75**2)).all()
    assert (t[:,2:5,16:]==5.5*(1.-.75**2)).all()
    assert (t[:,5:7,:16]==3.*(1.-.75**3)).all()
    common=torch.randn(1,8,6)
    terms=torch.randn(1,5)
    orig=Cross("cross")
    data=(v,common,valid,terms)
    for a in ARMS:
        layer=Edit(a)
        layer.load_state_dict(orig.state_dict())
        assert torch.equal(layer(*data)[0],orig(*data)[0])
        layer.send.weight.data.normal_()
        other=v.clone()
        other[:,7]=1000
        assert torch.equal(layer(*data)[0],layer(other,*data[1:])[0])
    assert fit.seal()==fit.DECK
    print("STANZA context, padding and initial parity OK")


if __name__=="__main__":check()
