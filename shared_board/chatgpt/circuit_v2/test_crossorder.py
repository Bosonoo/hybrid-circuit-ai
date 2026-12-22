"""CROSSORDER. Verify disjoint data, masked teaching, held semantics and live gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import crossorder_fit as fit
from crossorder_fit import course,world


def aggregate():
    table=[dict(form=u,request=k,order=r,j=j,draw=d,success=1)
           for u,k,r in world.PANELS for d in (0,1) for j in range(world.N)]
    out,rows=world.pairs(table)
    assert all(t["gate"] and t["all_six"]==24 for t in out)
    assert len(rows)==144
    r=next(x for x in table if x["form"]==world.HOLD[0] and x["request"]=="story" and x["order"])
    r["success"]=0
    out,_=world.pairs(table)
    assert out[-2]["lost"]==1 and out[-2]["all_six"]==23
    good={k:24 for k in (*world.WRITING,"n")}
    check={k:dict(totals=out,retention=good.copy()) for k in world.LEVELS}
    assert all(r["passed"] and not r["advantage"] for r in world.compare(check))
    check["either"]["retention"]["role"]-=1
    assert not world.compare(check)[2]["retained"]
    for r in (0,1):
        p=(world.HOLD[1],"job",r)
        a,b=world.facts(p[0],0)
        def mark(t):
            return world.grade(p,0,dict(text=t,reason="end",ids=[1],blocked=0))
        assert mark(a)["success"] and not mark(b)["success"] and mark(b)["echo"]
        assert not mark(a+".")["success"] and mark(a+".")["only"]


def target():
    x=torch.zeros((2,3,4),requires_grad=True)
    y=torch.tensor([[-100,-100,1],[2,-100,1]])
    loss,parts,ok,ids=fit.loss(x,y)
    loss.backward()
    assert not x.grad[y.eq(-100)].count_nonzero()
    assert x.grad[0,2,1]==2*x.grad[1,2,1]
    assert torch.equal(parts,loss.expand(2))
    assert not ok.any() and not ids.any()


def reader(h,a,i):
    first,_,parent=fit.old.inherited(h,a,i,"early")
    data=course.generate(h,i)
    x=torch.from_numpy(data[0][0,0,:2]).long()
    y=torch.from_numpy(data[1][0,:2]).long()
    cfg=fit.method(a,i,"front",parent,data[-1])
    net=first.net
    before=fit.immutable(net)
    with torch.no_grad():
        z,_=net(x)
    net.goal.requires_grad_(True)
    assert before==fit.immutable(net)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==cfg["changed"]
    t,_=net(x)
    assert torch.equal(t.detach(),z)
    loss=fit.loss(t,y)[0]
    loss.backward()
    assert net.goal.contacts.weight.grad.norm()>0 and net.goal.send.weight.grad.norm()>0
    assert fit.checksum(net)==parent["sha256"] and before==fit.immutable(net)
    assert torch.isfinite(t).all()
    print(a,i,cfg["changed"],parent["count"],"parent parity and gradient",float(loss.detach()))


def run():
    torch.set_num_threads(1)
    assert course.frozen()==fit.LOCK and world.lock()==fit.CASES
    aggregate()
    target()
    if len(sys.argv)==4:
        reader(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
    elif len(sys.argv)==2:
        for i in range(1,4):
            p,y,k,record=course.generate(Path(sys.argv[1]),i)
            for a in range(2):
                t=torch.from_numpy(p[a])
                active=torch.from_numpy(y).ne(-100)
                start=active.int().argmax(2)
                assert (t.gather(2,start.unsqueeze(-1))==2).all()
                assert ((t==2).sum(2)==1).all()
                assert not (t[active]<2).any()
            print(i,record["trials"],record["answer_ticks"])
    print("CROSSORDER tests passed")


if __name__=="__main__":
    run()
