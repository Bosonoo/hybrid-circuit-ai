"""SUBTEXT. Matched lexical interventions, isolation, lesson gradients and masking."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_cases as c
import subtext_fit as z
from subtext_fit import torch,cell,base,data,QUOTED,TRAIN


def test():
    stats=c.audit()
    assert stats["test"]==data.TEST
    assert [x[2]for x in stats["lessons"]]==[b for a in data.LOCK for b in a]
    assert [x[3]for x in stats["lessons"]]==[a for a in data.WORDS for _ in TRAIN]
    for i in (1,2,3):
        for k in range(128):
            t=[c.batch(i,k,a)for a in TRAIN]
            assert len({tuple((tuple(s.split('"')[::2]),y)for s,y in b)for b in t})==1
            assert len({tuple(len(c.words(s))for s,y in b)for b in t})==1
            for (r,y),(s,v)in zip(t[1],t[2],strict=True):
                for p,q in zip(r.split('"')[1::2],s.split('"')[1::2],strict=True):
                    if p!=q:assert p[:-1]in {u for _,u in c.LEX[12:]}and q[:-1]in c.ALTERNATES
        count=sum(j//128%4==k%4 for j,k in enumerate(base.stream(i)*4))
        assert count==1024
    m=cell.create(1,"middlecov")
    def inputs(n,width):
        x=torch.randn(n,width,136)
        x[:,:,39]=0
        live=torch.arange(width)[None,:]<torch.randint(7,width+1,(n,1))
        return x,None,live
    def route():
        y=torch.arange(32)%4
        tags=torch.where(y>1,4,-1)
        return inputs(32,14),y,tags,tags
    views=(route(),route())
    q=(inputs(32,14),torch.arange(32)%2)
    y=z.splice(q,(q[0][0][list(QUOTED)],q[0][2][list(QUOTED)]))
    assert all(torch.equal(a,b)for a,b in zip(m(q[0]),m(y[0]),strict=True))
    def result(lesson,arm,task):
        m.zero_grad(set_to_none=True)
        loss,row=lesson(m,views,task,arm)
        loss.backward()
        assert m.local.weight.grad.norm()>0 and m.intent.weight.grad.norm()>0
        return row,z.fingerprint([p.grad for p in m.parameters()if p.grad is not None])
    goal=result(base.lesson,"equal",q)
    rule=z.code()
    with z.reuse():
        assert rule==base.code()
        for a in TRAIN:
            assert result(base.lesson,a,y)==goal
        for width in (10,18):
            t,_,v=inputs(16,width)
            u=z.splice(q,(t,v))
            assert u[0][0].shape==(32,max(width,14),136)
            assert torch.equal(u[-1],q[-1]) and torch.equal(u[0][0][list(QUOTED),:width],t)
            assert not u[0][-1][list(QUOTED),width:].any()
            assert result(base.lesson,"many",u)!=goal
    assert base.lesson==z.OBJECTIVE and base.code==z.PARENT
    print("SUBTEXT 9 curricula, assignment balance, masks, unchanged loss and exact gradients passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    test()
