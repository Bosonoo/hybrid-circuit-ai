"""KEYSTONE. Verify held materials, real CPU parent, and both sentences in context."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_cases as q
from brocade_cases import pin


def prepare(home,i):
    import keystone_read as read
    from keystone_train import lab as t
    from keystone_train import torch,prepare as restore,fingerprint
    assert pin(read.goal(i))==read.PURPOSE[i-1]
    assert pin(read.w.deck())==read.tr.PIN
    check=read.sel
    net,part,_,lex,s,cfg=restore(home,home/"v2inlet27",i,"after","cpu",False)
    assert not any(p.requires_grad for p in net.parameters())
    print("KEYSTONE CPU",i,cfg["total"],cfg["first"][:16],flush=True)
    a,b=[t.packet(i,1,lex,s,"cpu",kind)for kind in ("after","before")]
    assert a[0].shape==b[0].shape
    assert all(torch.equal(u,v)for u,v in zip(a[2]+a[3],b[2]+b[3],strict=True))
    assert a[-1]!=b[-1]and a[-1][3:]==b[-1][3:]
    assert all(torch.equal(u,v)for u,v in zip(a[0][2:],b[0][2:],strict=True))
    words=a[0][:2,:16]
    pulse=torch.zeros(2,16,640)
    origin=t.u.base.voltage(net.writer,words)
    for depth in (3,12):
        y,st,last=t.voltage(net.writer,words,pulse,depth)
        assert torch.equal(y,origin[0])and torch.equal(last,origin[2])
        assert fingerprint(st)==fingerprint(origin[1])
        prior=pulse.detach().clone().requires_grad_(True)
        sig=t.voltage(net.writer,words,prior,depth)[0]
        out=torch.autograd.grad(sig[:,:8,15].sum(),prior)[0]
        assert out[:,:8].abs().sum()>0 and torch.isfinite(out).all()and not out[:,8:].any()
        assert torch.equal(t.u.base.voltage(net.writer,words)[0],y)
        print("placement",depth,"gradient",float(out.abs().sum()),"future zero",flush=True)
    gate,info=check.load(home,i,"rc","cpu")
    extra,saved=read.carry.load(home,i,"carry","cpu")
    assert fingerprint(s.body.cpu())==info["cfg"]["view"]
    assert fingerprint(extra.state_dict())==saved["rows"][-1]["net"]
    net["threader"]=gate
    net["treadle"]=extra
    assert sum(p.numel()for p in net.parameters())==52631190
    print("author contacts and parameters verified",flush=True)


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for i in map(int,sys.argv[2:]):prepare(Path(sys.argv[1]),i)
