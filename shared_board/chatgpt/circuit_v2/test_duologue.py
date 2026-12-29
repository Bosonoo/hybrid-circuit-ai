"""DUOLOGUE. Make the retained teaching terms and contrast explicit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from duologue_fit import torch,cell,previous,prior,fingerprint,x,signed,lesson,ARMS


def test():
    m=cell.create(1,"middlecov")
    z=prior.create(1,"middlecov")
    assert fingerprint(m.state_dict())==fingerprint(z.state_dict())
    def batch():
        v=torch.arange(16)[None,:] < torch.randint(8,16,(32,1))
        bank=torch.rand(32,16,136)
        mid=torch.randn(32,16,96)
        b=(bank,mid,v)
        u=x.mapped(b,"middlecov")
        before=m(u)
        assert all(torch.equal(r,t)for r,t in zip(before,z(b),strict=True))
        bank[:,:,40:]=10
        assert all(torch.equal(r,t)for r,t in zip(before,z(b),strict=True))
        return u
    def route():
        y=torch.arange(32)%4
        labels=torch.where(y>1,4,-1)
        return batch(),y,labels,labels
    a,b=route(),route()
    proposal=batch(),torch.arange(32)%2
    expected,receipt=previous.combined(m,"balanced",((a,a,b),(None,proposal,proposal)),1)
    logits=m(proposal[0])[0]
    for arm in ARMS:
        loss,row=lesson(m,(a,b),proposal,arm)
        if arm=="together":
            assert torch.equal(expected,loss)
            assert all(row[k]==v for k,v in receipt.items())
        else:
            adjustment=signed(logits,"shift"if arm=="shifted"else arm)
            torch.testing.assert_close(loss,expected+adjustment*.05/3)
            assert adjustment.item()>0
        m.zero_grad(set_to_none=True)
        loss.backward()
        for head in (m.local,m.intent,m.at,m.kind,m.select):
            assert head.weight.grad.norm()>0
    before=fingerprint(m.state_dict())
    model=prior.create(1,"middlecov")
    assert before==fingerprint(model.state_dict())
    print("DUOLOGUE source isolation, equal objectives and five positive gradients passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    test()
