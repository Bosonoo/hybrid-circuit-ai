"""One three-current visual keyboard. No knowledge of the requested task."""
import torch
from keywayr_cell import Surface
from ribbon_cell import Ribbon


TEMPERATURE=.60


def sample(scores,prng,mask):
    """The same rule on every output contact. Mask device limitations only."""
    assert scores.shape==mask.shape==(4096,) and scores.device.type=="cpu"
    gen=torch.Generator().set_state(prng)
    u=torch.rand((),generator=gen,dtype=torch.float64)
    p=(scores.double().masked_fill(~mask,-torch.inf)/TEMPERATURE).softmax(-1).cumsum(-1)
    k=int((p<=u).sum())
    assert k<4096 and bool(mask[k])
    return k,gen.get_state()


class DeskWriter(Ribbon):
    def __init__(self,root,seed,kind,core,alphabet):
        Surface.__init__(self,root,kind,seed,False,48)
        self.net=core
        self.port=alphabet
        self.seed=seed

    def propose(self,st,scores):
        k,rng=sample(scores,st.rng,self.port.mask)
        st=st._replace(rng=rng,memory=st.memory._replace(index=0),pending=k)
        if k==3:
            _,value=self.net(torch.tensor([[k]]),st.language)
            st=st._replace(language=value)
        return st
