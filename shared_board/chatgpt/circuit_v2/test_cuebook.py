"""CUEBOOK offline contract tests. Deterministic stand-in only. No study grade."""
import sys
import io
import struct
import os
from pathlib import Path
import torch
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebook_run as u
import cuebook_gate as g
import cuebook_read as r
import cuebook_memory as m
import cuebook_receive as receive
import cuebook_wire as wire


class Mini(torch.nn.Module):
    """Serial dependency and a deterministic stop for inexpensive I/O tests."""
    def initial(self,n):
        return ((torch.zeros(n,1),),)
    def forward(self,tokens,state=None):
        if state is None:state=self.initial(len(tokens))
        level=state[0][0]
        z=torch.full((*tokens.shape,4096),-100.)
        for j,c in enumerate(tokens.T):
            level=(level+1.).masked_fill(c[:,None]<3,0.)
            z[:,j,3]=100.*(level[:,0]>=3.)
            z[:,j,140]=100.*(level[:,0]<3.)
        return z,((level,),)


def framing():
    assert len(wire.schema())==83
    data=io.BytesIO()
    data.write(wire.HEADER)
    ref={}
    for k in wire.schema():
        b=b"{}" if k.endswith(".json")else bytes(4)
        ref[k]=b
        data.write(struct.pack(">I",len(b)))
        data.write(sha256(b).digest())
        data.write(b)
    value=data.getvalue()
    assert receive.packet(value)==ref
    for forbidden in (value[:-1],bytes(100),value+b"x",value[:-1]+b"y",wire.HEADER+bytes(4)):
        try:receive.packet(forbidden)
        except ValueError:continue
        raise AssertionError("invalid accepted")


@torch.no_grad()
def branch_test(bank,material,exam):
    rng=torch.Generator().manual_seed(105)
    model=Mini()
    clock=r.r.Clock(model,"cpu")
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    rolls=torch.tensor(exam["noise"],dtype=torch.float64)
    account=r.Sight(bank,material,False)
    swapped=r.Sight(bank,material,True)
    bank.weights.weight.zero_()
    bank.weights.bias[0]=150.
    for idx in [("retained",0,1),("common",1,0),("novel",3,1)]:
        single=r.r.examine(clock,mask,exam,idx,rolls,False)
        z,first=r.visit(clock,mask,exam,idx,rolls,account)
        assert z==single and (z,first)==r.visit(clock,mask,exam,idx,rolls,account)
        alt,copy=r.visit(clock,mask,exam,idx,rolls,swapped)
        assert alt==z
        if idx[0]!="retained":
            assert first["story"]["evidence"]!=copy["story"]["evidence"]
            assert first["story"]["source"]==copy["story"]["source"]
    # Split a turn, including a live spelling impulse and a real issued piece.
    bank.weights.bias.zero_()
    p=torch.randn(12,4096,generator=rng)
    optic,choice=account.first(("novel",2,1),0)
    first=torch.ones(12,dtype=torch.bool)
    cur,prob,mass=bank.currents(p,optic,choice,first,bank.initial(12))
    chosen=bank.table[0,1].index_select(0,choice[:,1].argmax(1))
    carry=bank.commit(chosen,mass)
    assert carry.sum()>0
    after=bank.currents(cur,optic,choice,~first,carry)
    replay=bank.currents(cur.clone(),optic.clone(),choice.clone(),~first,carry.clone())
    assert all(torch.equal(x,y)for x,y in zip(after,replay,strict=True))
    assert not bank.commit(torch.zeros_like(chosen),mass).any()


def main(h):
    u.b.check(h)
    framing()
    i=1
    xx,y,_,_=u.d.lesson.generate(h,i)
    a=u.d.build(h,i,(xx[0],y))
    assert u.w.stamp(m.direct(a))==u.PLAN[0]
    bank,facts=m.rebuild(i,a)
    assert facts["gate"]==2795
    branch_test(bank,a,u.b.pack.prompts(h,i))
    x=torch.from_numpy(xx[0]).long()
    y=torch.from_numpy(y).long()
    features,target=g.examples(bank,Mini(),x,y,a)
    assert features.shape==(42139,558)and torch.bincount(target).tolist()==[40411,432,432,432,432]
    # The feature builder does not read timing labels or answer targets.
    other=dict(a)
    other["labels"]=a["labels"].copy()
    other["labels"][other["labels"]>=0]=(other["labels"][other["labels"]>=0]+1)%5
    z,alt=g.examples(bank,Mini(),x,torch.zeros_like(y),other)
    assert not torch.equal(target,alt)and torch.equal(features,z)
    print("CUEBOOK fixture verified",len(features),len(wire.schema()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]).resolve())
