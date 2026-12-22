"""DESKBRIEF smoke. Separate labels from observation, twin exchange and exact spelling."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deskbrief as d


def smoke():
    y=torch.zeros((4,3,10),dtype=torch.long)
    y[:,:,0]=torch.tensor([[61,85,88],[65,93,91],[77,85,88],[81,93,91]])
    y[:,:,1]=3
    other=torch.tensor([1,0,3,2])
    twin=torch.tensor([2,3,0,1])
    k=d.target_for(y,other,twin,"twin")
    assert torch.equal(k,y[twin])
    q=d.target_for(y,other,twin,"request")
    assert torch.equal(q[:,1:],y[other,1:]) and torch.equal(q[:,0],y[:,0])
    clear=torch.ones_like(k,dtype=torch.bool)
    assert d.exact(k,clear,k).all()
    assert not d.exact(k,clear,y)[:,0].any()
    clear[:,0,1]=False
    assert not d.exact(k,clear,k)[:,0].any()
    k[:,0]=0
    assert not d.exact(k,clear,k)[:,0].any()
    x=torch.zeros(4,32,72)
    x[:,:3,-1]=1.
    a=torch.zeros(4,32,10,dtype=torch.long)
    b=a.clone()
    a[:,0:2]=y[:,1:]
    b[:,0]=y[:,0]
    q=x[:,None].repeat(1,3,1,1)
    sheet=[d.cell.Sheet(x,t) for t in [a,b]]
    nets={m:d.r.fresh("local",1) for m in d.MODES[:5]}
    z=d.compare((sheet,q,other,twin,y,None),nets)
    for role in d.ROLES:
        assert z["joint"]["counts"][role+"_visible"]==4
        assert z["twin"]["counts"][role+"_visible"]==4
    assert z["no_page"]["counts"]["name_visible"]==0
    assert z["no_request"]["counts"]["job_visible"]==0
    assert z["no_request"]["counts"]["item_visible"]==0
    assert z["twin"]["counts"]["eligible"]==4
    y[:,0]=0
    alt=d.compare((sheet,q,other,twin,y,None),nets)
    assert all(alt[m]["proof"]==z[m]["proof"] for m in d.MODES)
    assert not d.passed(z)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        smoke()
    print("DESKBRIEF checks passed")
