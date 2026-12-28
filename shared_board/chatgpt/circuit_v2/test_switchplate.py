"""Check inherited behaviour, silence, mixed controls, masking, gradients and a held prefix."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_fit as f
from switchplate_fit import c,cell,torch,F,pin,world


def close(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,(list,tuple)):
        for u,v in zip(a,b,strict=True):close(u,v)
    else:assert a==b


def test(h,out,i):
    floor,layer,s,note=f.source(h,out,i)
    assert c.course(i)==f.PINS[i-1]and cell.TOTAL==8427
    torch.manual_seed(i+19574)
    net=cell.Contact().eval()
    b=list(world.course(i,1,"vary"))
    seen=s.lines([r[0][0]for r in b])
    bank=floor.initial(len(b))
    subject=cell.inherited.empty(bank)
    with torch.no_grad():
        plain=cell.inherited.contact(floor,layer,bank,seen,subject,"both")
        z=cell.step(floor,layer,net,bank,seen,subject)
        close(z[:-1],plain)
        assert not z[-1][5].any()and not z[-1][6].any()
        bank=z[0];subject=z[3]
        before=f.fingerprint((bank,subject))
        inputs=s.lines([r[1][0]for r in b])
        p=cell.inherited.contact(floor,layer,bank,inputs,subject,"both")
        for a in cell.VARIANTS:
            y=cell.step(floor,layer,net,bank,inputs,subject,a)
            close(y[:-1],p)
        for case in ("ask","quiet","switch"):
            fake=[(row[1][0],case,row[-1],None)for row in b]
            observation=s.lines([r[0]for r in fake])
            close(cell.step(floor,layer,net,bank,observation,subject),cell.step(floor,layer,net,bank,inputs,subject))
        assert before==f.fingerprint((bank,subject))
        # A changed role label cannot change a reply pathway. Changing an observation can.
        current=net(inputs)[-1]
        altered=s.lines([r[1][0]for r in world.course(i,1,"steady")])
        assert not torch.equal(net(altered)[-1],current)
        assert current.abs().max()<=1.00001
        assert cell.apply(floor,bank,current).shape==(4,15,32)
        assert all(len(s.ids(word))<=4 for r in c.deck()for role in r[6]for word in role)
    # No optimiser step. The initial neutral branch can still be taught.
    for arm in cell.ARMS:
        model=cell.Contact()
        for j in (1,8):
            data=f.make(s,c.sample(i,j,arm))
            model.zero_grad(set_to_none=True)
            class Blank:
                def zero_grad(self,**kwargs):model.zero_grad(**kwargs)
                def step(self):pass
            f.step(model,Blank(),data,arm=="guide")
            assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
            if j==1:assert all(q.grad.abs().max()>0 for q in model.parameters())
    f.check(h,__import__("time").monotonic())
    print("SWITCHPLATE test",i,pin(note)[:16],cell.TOTAL,flush=True)


if __name__=="__main__":
    f.setup()
    h,out=map(Path,sys.argv[1:3])
    for i in sys.argv[4:]:
        if i!="test":test(h,out,int(i))
