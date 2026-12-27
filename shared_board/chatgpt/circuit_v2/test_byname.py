"""BYNAME. Known-numerical chain, displacements, masks and discontinuous evidence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_cell as b
from byname_cell import torch,m,ADDR,F,CHOICES
import byname_cases as c


def run():
    torch.set_num_threads(1)
    torch.manual_seed(3830773)
    c.check()
    # Orthogonal signs and distinct payloads make the independent reference exact.
    h=torch.ones(1,1)
    for _ in range(6):
        h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
    h=h/8.
    states=torch.zeros((5,ADDR,m.VALUE))
    target=torch.randn(4,m.COUNT,m.BITS)
    for length in range(5):
        for t in range(length):
            v=torch.cat((8.*h[t+1],target[t].flatten()))
            states[length]+=h[t,:,None]*v[None]
    saved=states.clone()
    raw=b.read(states,h[0].repeat(5,1))
    n,rms=b.amount(raw)
    assert n.tolist()==list(range(5))
    assert torch.equal(saved,states)
    assert torch.allclose(rms,(torch.arange(4)[None,:]<n[:,None]).float(),atol=1.e-5)
    previous=torch.randn(5,CHOICES,m.BITS)
    result,k,*_=b.project(previous,raw,"settle")
    assert k.tolist()==[0,0,0,1,2]and torch.equal(result[:3],previous[:3])
    for i in (3,4):
        truth=F.normalize(target[i-3:i,:,:][:,:b.WIDTH].reshape(CHOICES,m.BITS),dim=-1)
        assert torch.allclose(truth,result[i],atol=1.e-5)
    assert torch.equal(b.project(previous,raw,"base")[0],previous)
    assert b.project(previous,raw,"once")[1].tolist()==[1]*5
    assert b.project(previous,raw,"offset",n.flip(0))[1].tolist()==[2,1,0,0,0]
    gap=raw[-1:].clone()
    gap[:,1,:ADDR]=0.
    assert b.amount(gap)[0].item()==1
    gap[:,:,:ADDR]=b.LEVEL+.0001
    assert b.amount(gap)[0].item()==4
    gap[:,2,:ADDR]=b.LEVEL-.0001
    assert b.amount(gap)[0].item()==2
    print("BYNAME numerical contacts and depth controls passed")


if __name__=="__main__":run()
