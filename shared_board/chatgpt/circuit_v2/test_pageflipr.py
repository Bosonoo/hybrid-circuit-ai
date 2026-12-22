"""PAGEFLIPR deck and readout checks independent of fitted weights."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflipr_cases as task
import pageflipr_cell as control
from pageflip_run import parent
from duplex_cell import Filter
from inset_cell import ROWS,KEY,TOTAL


def test():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    locked=task.lock(parent.practice())
    print(locked,flush=True)
    print("earlier neutral lines over one display row",sum(len(k)>68 for k,_ in parent.practice()))
    net=Filter()
    bank=net.initial(4)
    for k in range(20):
        bank[:,k,KEY:]=net.alphabet[8+k].repeat(10)
    cue=torch.randn(4,ROWS,72)
    cue[:,:,-1]=1.
    assert control.features(net,cue).shape==(4,145)
    b=bank.clone()
    query=cue.clone()
    original=net.attend(bank,cue)
    no=torch.zeros(4,33)
    no[:,0]=1.
    for prob in (no,torch.full_like(no,1./33)):
        result=control.steer(original,bank,prob)
        assert all(torch.equal(x,y) for x,y in zip(original,result,strict=True))
    head=torch.eye(33)[torch.tensor([17,18,19,29])]
    shifted=control.steer(original,bank,head)
    assert torch.equal(shifted.value[:3,0],net.alphabet[torch.tensor([24,25,26])])
    assert not shifted.value[3].any() and shifted.level[3]==0.
    assert torch.equal(cue,query) and torch.equal(b,bank)
    assert len(task.EDGES)==248 and len(task.QUESTIONS)==9
    page="Lantern gold glow. "+("Later. "*48)+"Next step here."
    assert task.truth(0,5,page,"")[0]=="gold"
    assert task.truth(0,7,page,"")[0]=="glow"
    scores={}
    for e in task.EDGES:
        scores[e]=dict.fromkeys(("hit","eligible","inspected","grounded","correct_use","requested",
                 "aimed","turned","violation","look","file","limit","quiet_ok","available","ticks",
                 "legible","granted","total_raw","presses","submitted","wrong_contact","wrong_proposal"),0)
    assert task.summary(scores)["passed"]==0
    for k,x in scores.items():
        if k[-1]=="learned":
            x.update(eligible=1,inspected=1,grounded=1,hit=int(k[3]!=4),quiet_ok=int(k[3]==4))
    assert task.summary(scores)["passed"]==1
    scores[0,0,1,4,"learned"]["violation"]=1
    assert task.summary(scores)["passed"]==0
    print("PAGEFLIPR row shift, no writes, lack of evidence and negative control passed")


if __name__=="__main__":
    test()
