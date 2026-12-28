"""SPAREKEY. Competing local deposits into the fixed association matrix."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import billfold_cell as memory
from billfold_cell import torch,deposit,key

SHAPES=("soft","share","redundant","conflict","global","sham")


def scale(a,p,mode):
    assert mode in SHAPES
    m=p.sum(2)
    if mode=="soft":return torch.ones_like(m)
    similarity=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
    similarity=similarity.masked_fill(torch.eye(p.size(1),device=p.device,dtype=torch.bool),0.)
    collisions=(similarity@m.unsqueeze(2)).squeeze(2)
    if mode=="share":return (1.+collisions).reciprocal()
    if mode=="redundant":return (1.-collisions).clamp(0.,1.)
    t=p@a
    loss=(m[:,:,None]*m[:,None,:]-t@t.transpose(1,2)).clamp_min(0.)
    amount=(1.-(loss*similarity).sum(2)).clamp(0.,1.)
    if mode=="global":
        gain=(amount*m).sum(1,True)/m.sum(1,True).clamp_min(1.e-15)
        return gain.clamp(0.,1.).expand_as(m)
    return amount.clone()if mode=="sham"else amount


def step(floor,layer,net,bank,seen,prior,shape):
    output,logged=memory.step(floor,layer,net,bank,seen,prior,"both")
    normal,p=logged[:2]
    changed=p*scale(key(seen),p,shape)[:,:,None]
    update=deposit(normal,seen,changed)
    return (update,*output[1:]),(*logged,changed)
