"""Numerical equivalence of SEAFARER's device write and unmodified read sites."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seafarer_cell import Reader,write,torch,switch
from switchman_cell import Task
import stowage_run as ref


def check(device):
    torch.manual_seed(8423)
    n,t=12,25
    bank=torch.zeros(n,64,256,device=device)
    extra=bank.new_zeros(n,64,64)
    for step in range(6):
        value=torch.randn(n,t,256,device=device).sign()
        addr=value[:,:,:64]/8.
        prob=torch.randn(n,t,t,device=device).softmax(-1)*torch.rand(n,t,1,device=device)
        previous=bank.clone()
        expected,carry=write(bank,extra,addr,prob,value)
        assert torch.equal(bank,previous)
        if device=="cpu":
            class Layer:
                def activity(self,seen):return addr,prob
            updated=ref.write(Layer(),(bank,extra),(None,value),"register")
            assert torch.equal(updated[0],expected)and torch.equal(updated[1],carry)
        if step==0:assert torch.allclose(expected,switch.write(bank,addr,prob,value),atol=2.e-6,rtol=1.e-6)
        bank,extra=expected,carry
    p=switch.Gate("rc").to(device)
    p.choose.weight.data.normal_()
    p.echo[2].weight.data.normal_()
    q=Task("bound").to(device)
    m=Reader(p,q)
    x=torch.randn(n,t,136,device=device)
    obs=x,torch.randn(n,96,device=device),torch.arange(t,device=device)[None,:]<torch.arange(1,n+1,device=device)[:,None]
    before=switch.outcome(p,bank,addr,obs)
    after=switch.outcome(m,bank,addr,obs)
    assert all(torch.equal(a,b)for a,b in zip(before[1:],after[1:]))
    assert torch.equal(q(obs)[0],after[0])
    assert "instruction.weight"not in m.state_dict()
    print("SEAFARER",device,"bounded write, sites, pulses, unchanged snapshots and terminal quality OK")


if __name__=="__main__":
    assert not sys.flags.optimize
    torch.set_num_threads(1)
    check("cpu")
    if torch.cuda.is_available():check("cuda")
