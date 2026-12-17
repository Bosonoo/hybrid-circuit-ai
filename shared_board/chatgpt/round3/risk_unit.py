"""R3SAMPLER. Check the event, the prediction boundary and the six-look limit."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from risk_cell import event,stop,LOOKS,ARMS,TOLERANCE
from sample_unit import verify


def sanity():
    verify()
    x=torch.tensor([0.,0.,0.,0.])
    y=torch.tensor([TOLERANCE,TOLERANCE+.001,-.31,0.])
    assert event(x,y).tolist()==[0.,1.,1.,0.]
    c=torch.tensor([.6,.91,.99,1.])
    p=torch.tensor([.01,.05,.06,.41])
    assert stop(c,p,3,"future").tolist()==[False,True,False,False]
    assert stop(c,p,3,"mean").tolist()==[False,True,True,False]
    assert stop(c,p,3,"confidence").tolist()==[False,True,True,True]
    for m in ARMS:
        assert stop(c,p,LOOKS,m).all()
    print("binary event and all alternatives ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    sanity()
