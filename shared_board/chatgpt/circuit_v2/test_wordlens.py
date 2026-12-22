"""WORDLENS. Check oracle isolation, tie fallback and release at a known stop."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordlens_cell as c
from inset_cell import Inset,Reading
from turnpage_cell import Return

def test_probe():
    torch.manual_seed(222)
    net=Inset()
    field=Return(net)
    body=((torch.zeros(3,4),),)
    state=(torch.zeros(3,4096),body,None)
    bank=net.initial(3)
    bank[:,:3,c.KEY:c.KEY+c.LINES]=net.alphabet[45]
    bank[:,:3,c.KEY+c.LINES:c.KEY+c.LINES*2]=net.alphabet[3]
    p=bank[:,:,c.KEY].ne(0)
    scores=torch.zeros(3,c.ROWS)
    scores[:,:3]=torch.tensor([[.1,.6,.2],[.3,.3,.3],[0.,0.,0.]])
    mark=torch.zeros_like(p)
    mark[:2,2]=True
    assert c.designate(scores,mark,p,"winner").tolist()==[1,-1,-1]
    assert c.designate(scores,~mark,p,"winner").tolist()==[1,-1,-1]
    assert c.designate(scores,mark,p,"marked").tolist()==[2,2,-1]
    assert c.designate(scores,mark,p,"wrong").tolist()==[0,0,-1]
    off=scores[:,0]*0.
    raw=Reading(scores.new_zeros(3,c.DIGITS,c.LINES),scores,off,off,scores.sum(1))
    seen=c.replace(raw,bank,c.designate(scores,mark,p,"marked"))
    assert seen.value[-1].eq(raw.value[-1]).all()
    old=c.boot(field,state,bank,seen,False)
    new=c.boot(field,state,bank,seen,True)
    assert old[0][0].argmax().item()==new[0][0].argmax().item()==45
    assert torch.equal(old[1][-1][0],new[1][-1][0])
    assert not old[1][-1][1][0,c.LINES:].ne(0.).any()
    assert new[1][-1][1][0,c.LINES:].ne(0.).any()
    assert torch.equal(old[0][-1],state[0][-1]) and torch.equal(new[0][-1],state[0][-1])
    assert not raw.value.ne(0.).any()

if __name__=="__main__":
    test_probe()
    print("WORDLENS tie, negative, handback and stop checks passed")
