"""SEEDBED. Check sampling, shared numbers and protection of heard pieces without a writer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seedbed_run as run
from seedbed_cell import torch
from seedbed_cell import dull,traces,uniforms,choose


def check():
    assert run.seal()==run.DECK
    for i in run.SEEDS:
        for n in range(4):
            u=uniforms(i,n)
            assert torch.equal(u,uniforms(i,n))
            assert torch.equal(u,u[:,::4].repeat_interleave(4,1))
            assert not torch.equal(u,uniforms(i,n+1))
    h=traces([[9,10,11,9,10,12,9,10,13,9,10,3],[10,11,12,3]],[{13},{12}])
    z=torch.arange(16).float()[None].repeat(2,1)
    changed,_=dull(z,[[9,10],[10,11]],h)
    assert torch.equal(changed[1],z[1])
    assert torch.equal(changed[0,:11],z[0,:11])and torch.equal(changed[0,13:],z[0,13:])
    assert torch.equal(changed[0,11:13],z[0,11:13]-2.)
    assert torch.equal(dull(z,[[10],[11]],h)[0],z)
    scores=torch.tensor([[-torch.inf,0.,0.,-torch.inf]]).repeat(5,1)
    v=choose(scores,1.,torch.tensor([0.,.1,.49,.51,.99]))
    assert v.tolist()==[1,1,1,2,2]
    print("SEEDBED cases and sampling passed",run.DECK)


if __name__=="__main__":check()
