"""CPU checks on the two target masks, directions of gradient flow and comparison decks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midscene_cases import extra
from midscene_tests import plan,batches
from midscene_teach import direct,parts_loss,targets,ARMS,torch


def run():
    row=torch.tensor([0,1,2,2,2,2,2,3,3,4,5,6,7])
    req=torch.tensor([1,1,0,3,4,4,5,4,1,4,3,1,0])
    mask=targets(row,req,1)
    assert extra(1)and not extra(2)and not targets(row,req,2).any()
    assert mask.nonzero().flatten().tolist()==[4,5,7]
    route=torch.arange(len(row))%3
    groups=[route==k for k in range(3)]
    base=torch.arange(1.,1.+3*len(row)).reshape(3,-1).requires_grad_()
    o,c=(direct(*base,groups,mask,w)for w in ARMS)
    plain,relay=parts_loss(*base[:2],groups)
    assert torch.equal(torch.stack(c),torch.stack([plain,base[2].mean(),relay]))
    assert torch.equal(torch.stack(c),torch.stack(direct(*base,groups,~torch.ones_like(mask),ARMS[0])))
    x,y=[torch.autograd.grad(sum(a),base)[0]for a in (o,c)]
    assert torch.equal(x[:,~mask],y[:,~mask])and x[:,mask].abs().sum()==0 and y[:,mask].min()>0
    assert len({plan(i)for i in (1,2,3)})==1
    assert all(sum(n for _,_,n,_ in batches(i))==88 for i in (1,2,3))
    print("MIDSCENE. Same non-target gradients. Physical-story mask and opposing requests verified.")


if __name__=="__main__":run()
