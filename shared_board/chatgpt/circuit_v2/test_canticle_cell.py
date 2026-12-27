"""Numerical and provenance checks for CANTICLE, local pre-existing alphabet only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import canticle_report
import canticle_teach as t
import canticle_train as fit
import canticle_read
from canticle_teach import p,u,torch
from damask_fit import Links


def check(home):
    torch.manual_seed(3409)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gains=0
    import test_storyfork
    test_storyfork.test()
    for i in (1,2,3):
        lex=t.ctl.Lexicon(home,i)
        surface=u.m.Surface(torch.randn(4096,640),lex.ids,True)
        floor=Links(surface.book,"residual")
        assert p.held(i)==t.PINS[i-1][0]
        assert fit.ARMS==p.ARMS and t.SLOTS==5
        with torch.no_grad():
            for j in (1,2,5,25,129,371,640):
                previous=None
                for a in p.ARMS:
                    x,(row,time,req,y,label),seen,targets,marker=t.packet(i,j,lex,surface,"cpu",a)
                    assert len(x)==8 and x.size(1)<=288
                    sig,m,loss=t.learn_floor(floor,seen,targets)
                    assert torch.isfinite(sum(loss)) and sig.shape[:2]==(8,5)
                    test=tuple([targets[0],*(torch.zeros_like(r)for r in targets[1:])])
                    sig2,m2,cost=t.learn_floor(floor,seen,test)
                    assert torch.equal(m,m2)and torch.equal(sig,sig2)and sum(loss)!=sum(cost)
                    patch=list(seen)
                    patch[0]=patch[0].clone()
                    patch[0][4::5]+=1.
                    after,mode,_=t.learn_floor(floor,patch,targets)
                    assert torch.equal(after[:,:4],sig[:,:4]) and torch.equal(mode[:,:4],m[:,:4])
                    drive=u.Drive()
                    torch.nn.init.normal_(drive.send.weight,std=.2)
                    val=drive(sig.flatten(0,1),seen,fit.PORT).view(8,5,640)
                    w,active,begin=u.emit(x,val)
                    assert w[active].abs().sum()>0 and not w[~active].any()
                    assert len(time)==int(active.sum())and torch.equal(begin[row,time]-1,req)
                    assert torch.equal(w[row,time],val[row,req])
                    assert torch.equal(y,x[row,time+1])
                    counts=(x.shape,y.tolist(),label.tolist())
                    if previous is not None:assert counts==previous
                    previous=counts
                    gains+=len(y)
    print("CANTICLE alignment, isolated labels, causal contacts and exposure,",gains,"outputs")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]))
