"""An artificial input selector checks both orders of the RULEPATCH exam.

This is a software fixture. It has no trainable parameters.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import rulepatch_exam as ex
class Artificial(torch.nn.Module):
    def forward(self,x,state=None):
        v=torch.zeros(len(x),32)
        if state is None:
            one=torch.nn.functional.one_hot(x[:,0]-1,num_classes=32).float()
            two=torch.nn.functional.one_hot(x[:,1]-24,num_classes=32).float()
            state=((one,two),(v,v))
        logits=state[0][0][:,:23]*3+state[0][1][:,:23]
        return logits,state

def main():
    ex.training.engine().setup()
    nn=Artificial()
    xx=[torch.tensor([[1+i%23,24+i//23,47] for i in range(n)]) for n in (300,115,114)]
    yy=[x[:,0]-1 for x in xx]
    a=ex.answers(nn,xx,yy,False)
    assert a==ex.answers(nn,xx,yy,True)
    assert a["natural"]["practice"]==300
    p=ex.grid.unpacked(a["letters"]["physical"],115**2)
    assert p==[i%23 for i in range(115)for j in range(115)]
    print('Artificial readout passed in both orders')


if __name__ == "__main__":
    main()
