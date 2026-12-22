"""INQUIRYR. Confirm splits and that only key and query contacts are trainable."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiryr_run as rev


def main():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    assert rev.cases.lock()==rev.LOCK
    trials=rev.cases.panel()
    assert len(trials)==128
    for j in range(64):
        a,b=trials[2*j:2*j+2]
        assert a["asks"]==b["asks"] and a["owner"]==b["page"] and a["page"]==b["owner"]
        assert a["targets"]==b["targets"][3:]+b["targets"][:3]
    for kind,count in (("local",12352),("gru",12512)):
        net=rev.r.fresh(kind,2).eval()
        params=rev.thaw(net)
        assert sum(v.numel() for v in params)==count
        assert all(v.requires_grad==k.startswith(("topic.","local.","near.")) for k,v in net.named_parameters())
        obs=torch.randn(2,32,72)
        obs[:,:,-1]=1.
        sheet=rev.cell.Sheet(obs,torch.randint(8,50,(2,32,10)))
        before=net.load_pair([sheet,sheet],torch.ones(2))
        assert not torch.equal(before[:,:16,:32],before[:,16:,:32])
        q=torch.randn(2,6,32,72)
        q[:,:,:,-1]=1
        val=net.hear(before,q)
        val.evidence.square().sum().backward()
        assert all(torch.isfinite(v.grad).all() for v in params)
        assert params[0].grad.abs().max()>0 and params[2].grad.abs().max()>0
        with torch.no_grad():
            for v in params:
                v.add_(.01*v.grad.sign())
        after=net.load_pair([sheet,sheet],torch.ones(2))
        assert torch.equal(before[:,:,32:],after[:,:,32:])
        assert not torch.equal(before[:,:,:32],after[:,:,:32])
    print("INQUIRYR matched questions, swapped facts, key gradients and spelling lock passed")


if __name__=="__main__":
    main()
