"""QUILTR. Local preflight before changing a shared reader."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quiltr_fit as f
from quiltr_fit import cell as c,torch,w,pin,F


def check(home,i):
    assert w.manifest()==f.DECK
    parent,s=f.base.load_base(home,i)
    floor=f.base.load(home,i,"keep",parent)[0]
    batch=next(w.course(i))
    data=f.make(floor,s,batch)
    (x,v),act,site,raw,yes,use=data
    assert x.shape[0]==64 and set(act.tolist())==set(range(8))
    shared=None
    for arm in w.ARMS:
        torch.manual_seed(83641)
        g=c.Gate(arm)
        assert g(x,v)[0].eq(0).all()
        opt=torch.optim.Adam(g.parameters(),lr=.004,foreach=False)
        state=f.fingerprint(g.state_dict())
        if arm=="rc":shared=state
        elif arm=="mean":assert state==shared
        for _ in range(2):res=f.update(g,opt,data)
        grads=[float(a.weight.grad.norm())for a in (g.echo[0],g.command,g.detail,g.pointer)]
        assert min(grads)>0 and state!=f.fingerprint(g.state_dict())
        g.eval().requires_grad_(False)
        z=g(x,v)
        ragged=g(F.pad(x,(0,0,0,3),value=.47),F.pad(v,(0,3),value=False))
        assert torch.allclose(z[0],ragged[0],atol=1.e-5,rtol=1.e-5)
        assert torch.allclose(z[1],ragged[1][:,:z[1].size(1)],atol=1.e-5,rtol=1.e-5)
        messages=w.switch()[:8]
        edge=s.lines([u[2][0]for u in messages])
        bank=floor.initial(len(messages))
        prior=c.empty(bank)
        before=f.fingerprint((bank,prior))
        for kind in w.CONTROL:
            answer=c.contact(floor,g,bank,edge,prior,kind,True)
            assert f.fingerprint(answer)==f.fingerprint(c.contact(floor,g,bank,edge,prior,kind,True))
        assert f.fingerprint((bank,prior))==before
        print("QUILTR",i,arm,c.PARAMETERS[arm],res["active"],"gradients",*[round(v,6)for v in grads])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for k in sys.argv[2:]:check(Path(sys.argv[1]),int(k))
