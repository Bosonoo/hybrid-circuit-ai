"""TANDEM. Verify scores use only past inputs. No training data needed."""
from pathlib import Path
import sys,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tandem_cell import make,torch,out,learn,transitions,F,VOCAB,Causal,FAMILIES


def close(a,b,err):
    torch.testing.assert_close(a,b,rtol=err,atol=err)


def stream(m,x):
    state=None
    result=[]
    for c in x.T:
        y,state=out(m,c,state,c>=0)
        result.append(y)
    return torch.stack(result,1)


def exercise(seed,arm):
    m=make(seed,arm,"small")
    x=torch.randint(8,128,(2,7))
    x[:,0]=0
    valid=torch.ones(len(x),dtype=torch.bool)
    old=m.sense(x)[0]
    y=F.linear(old,m.embedding.weight)
    proof=x.clone()
    proof[:,4:]=torch.randint(128,512,(2,3))
    changed=m.sense(proof)[0]
    assert torch.equal(old[:,:4],changed[:,:4])
    assert not torch.equal(old[:,4:],changed[:,4:])
    sequential=stream(m,x)
    close(y,sequential,5.e-5)
    with torch.no_grad():
        # Inactive streams are independently held. No recurrence or position advance.
        expected=[stream(m,x[j:j+1])for j in range(2)]
        state=None
        ix=[0,0]
        for active in ((1,1),(1,0),(1,0),(0,1),(0,0),(1,1),(1,1),(0,1),(0,1),(1,0),(1,1)):
            ids=torch.tensor([int(x[j,k])if v else 281 for j,(v,k)in enumerate(zip(active,ix))])
            prior=state
            logits,state=out(m,ids,prior,torch.tensor(active,dtype=torch.bool))
            if prior is not None:
                again,_=out(m,ids,prior,torch.tensor(active,dtype=torch.bool))
                assert torch.equal(logits,again)
            for j,v in enumerate(active):
                if v:
                    close(logits[j],expected[j][0,ix[j]],5.e-5)
                    ix[j]+=1
        assert ix==[7,7]
        if isinstance(m,Causal):assert state[0].sum(1).tolist()==ix
        else:assert sum(y.numel()for pair in state for y in pair)==2*2*m.depth*m.d
    target=x.roll(-1,1)
    target[:,:2]=-100
    target[:,-1]=-100
    loss,_,t=learn(m,x,target)
    assert t.numel()==8 and torch.isfinite(loss)
    check=F.cross_entropy(sequential.flatten(0,1),target.flatten())
    close(loss,check,1.e-5)
    p=tuple(m.parameters())
    a=torch.autograd.grad(loss,p)
    b=torch.autograd.grad(check,p)
    for ga,gb in zip(a,b,strict=True):
        assert ga.isfinite().all() and ga.norm()>0
        close(ga,gb,2.e-4)
    assert all(torch.equal(v,make_state[k])for make_state in [make(seed,arm,"small").state_dict()]
               for k,v in m.state_dict().items())
    main,extra=transitions(m,2,7,8)
    assert main>0 and (extra>0)==(arm=="causal")
    return tuple(float(z)for z in (loss.detach(),(y-sequential).abs().max().detach()))


def init():
    a,b=(make(1,t,"small")for t in FAMILIES)
    assert sum(p.numel()for p in a.parameters())==sum(p.numel()for p in b.parameters())
    for k,w in a.named_parameters():
        if w.ndim>1:assert torch.equal(w,b.state_dict()[k])
    for m in (a,b):
        assert m.embedding.weight.shape==(VOCAB,256)
        assert len({id(p)for p in m.parameters()})==1+m.depth*6


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    init()
    for arm in FAMILIES:
        print("TANDEM",arm,exercise(1,arm),flush=True)
        gc.collect()
