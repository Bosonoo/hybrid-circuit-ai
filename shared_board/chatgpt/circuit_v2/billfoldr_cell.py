"""BILLFOLDR. Transform the learned relative destination and null strengths."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import billfold_cell as memory
from billfold_cell import torch,deposit

SHAPES=("none","soft","square","fourth","margin")


def edges(scores,mode):
    assert mode in SHAPES
    prob=scores.softmax(-1)
    if mode=="none":return torch.zeros_like(prob[:,:,:-1])
    if mode=="margin":return (prob[:,:,:-1]*2.-1.).clamp(0.,1.)
    if mode=="soft":return prob[:,:,:-1]
    p=prob.square()
    if mode=="fourth":p=p.square()
    return (p/p.sum(-1,True))[:,:,:-1]


def step(floor,layer,net,bank,seen,prior,shape):
    output,logged=memory.step(floor,layer,net,bank,seen,prior,"both")
    p=edges(output[-1][2],shape)
    normal=logged[0]
    update=deposit(normal,seen,p)
    return (update,*output[1:]),(*logged,p)
