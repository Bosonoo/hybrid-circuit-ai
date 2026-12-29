"""PORTICO. Matching, reciprocal effects, send masks and alignment controls."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from portico_fit import torch,cell,fingerprint,source,reuse,base,code,TRAIN


def test():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    x=torch.randn(32,29,136)
    mask=torch.arange(29)[None,:]<torch.randint(1,30,(32,1))
    # These positions carry binary punctuation, never continuous random noise.
    x[:,:,32:39]=0
    x[:,8::9,36]=1
    x[:,3::9,38]=1
    obs=x,None,mask
    trace=cell.passage(x,mask,source.cell.create(1,"middlecov").steps,"close")
    assert trace.count_nonzero()>0 and not trace[:,9,:9].count_nonzero()
    def cost(m,z):
        m.zero_grad(set_to_none=True)
        logits,rank,site=m(z)
        loss=logits.square().sum()+.01*site[mask].square().sum()
        assert torch.isfinite(loss)
        loss.backward()
        for layer in (m.local,m.select,m.kind,m.intent,m.at):
            assert layer.weight.grad.norm()>0
        return (fingerprint([logits,rank,site]),fingerprint([p.grad for p in m.parameters()]))
    old=source.cell.create(1,"middlecov")
    ref=fingerprint(old.state_dict())
    control=cost(old,obs)
    updated={}
    for a in cell.ALL:
        m=cell.create(1,a)
        assert fingerprint(m.state_dict())==ref
        pair=cost(m,obs)
        updated[a]=pair
        if a in ("local","cut"):assert pair==control
        else:assert all(p!=q for p,q in zip(pair,control,strict=True))
        v=x.clone()
        v[~mask]=987
        assert cost(m,(v,None,mask))==pair
    assert updated["offset"]==updated["misplaced"]and len(set(updated.values()))==4
    h=torch.randn(32,29,48)
    rotated=cell.exchange(h,mask)
    for j,n in enumerate(mask.sum(1).tolist()):
        assert torch.equal(rotated[j,:n],h[j,:n].roll(-(n//2),0))
    assert not rotated[~mask].count_nonzero()
    fixed=code()
    for a in TRAIN:
        with reuse(a):
            m=base.cell.create(1,"middlecov")
            assert base.code()==fixed and m.mode==a and fingerprint(m.state_dict())==ref
            with torch.no_grad():
                for p in m.parameters():p.add_(.003)
            raw=source.cell.create(1,"middlecov")
            raw.load_state_dict(m.state_dict())
            m.mode="cut"
            assert cost(m,obs)==cost(raw,obs)
        assert base.cell is source.cell
    print("PORTICO local/cut gradients, learned-state parity, shift, input masks and 7047 weights verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
