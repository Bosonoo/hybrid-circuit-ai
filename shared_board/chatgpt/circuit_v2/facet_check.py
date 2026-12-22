"""FACET. Exercise the frozen parent and gradient through it without taking an optimizer step."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facet_fit as f


def check(h,a,i):
    f.setup("cpu",i)
    parent,path=f.source(h,a,i)
    net=None
    sig=None
    for k in f.COURSES:
        array,meta=f.data(h,i,k)
        cfg=f.method(h,a,i,k,parent,meta)
        x,y=f.piece(f.torch.from_numpy(array.astype("i4")),1)
        row=f.deck.ROWS[0]
        end=int(f.torch.where((y[row]&f.deck.ANSWER)>0)[0][-1])+1
        x=x[row:row+1,:end]
        y=y[row:row+1,:end]
        if net is None:
            net=f.original(a,path,cfg,False)
            with f.torch.no_grad():
                logits,old=net(x)
            sig=f.freeze(net,cfg)
            with f.torch.no_grad():
                after,new=net(x)
            assert f.torch.equal(logits,after)
            for layer_a,layer_b in zip(old,new,strict=True):
                assert all(f.torch.equal(u,v) for u,v in zip(layer_a,layer_b,strict=True))
        net.zero_grad(set_to_none=True)
        score,state=net(x)
        loss,_=f.purpose(score,y)
        loss.backward()
        assert all(p.grad is None for p in net.base.parameters())
        assert all(p.grad is not None and f.torch.isfinite(p.grad).all() for p in net.goal.parameters())
        norms=[float(mod.weight.grad.norm()) for mod in (net.goal.contacts,net.goal.send)]
        assert min(norms)>0 and f.checksum(net.base)==sig and f.checksum(net)==cfg["parent"]
        print(a,i,k,end,cfg["total"],cfg["trainable"],sum(t.numel() for b in state for t in b),
              f.signature(cfg),sig,*norms,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1])
    args=cli.parse_args()
    for i in args.seeds:
        for a in f.PARENTS:
            check(args.h,a,i)
