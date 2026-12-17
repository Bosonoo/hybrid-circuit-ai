"""Practice-only encoding and replay checks for R3FOCUS."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from focus_cell import build,sequence,packed,BANK,ROWS,checksum
from mep_world import AT


@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    world=sequence(31307,48)
    for tag in ("CC1","GD1"):
        net,receipt=build(tag)
        identity=checksum(net)
        st=net.initial(48)
        assert st.shape==(48,ROWS,BANK) and st[0].nbytes==8768
        for j in range(19):
            take=world.text[:,j],world.frames[:,j]
            old=st.clone()
            st,a,q=net.step(st,*take)
            words,w=net.lexical(q.literal)
            assert torch.equal(words[:,0],packed(take[0]))
            assert q.literal.min()>=0 and q.literal.max()<=1
            assert torch.isfinite(a.logits).all() and a.influence.sum(-1).max()<1.00001
            if j in AT:
                assert torch.equal(st,old)
                nxt,b,_=net.step(old,*take)
                assert torch.equal(nxt,st) and all(torch.equal(i,k) for i,k in zip(a,b))
        assert checksum(net)==identity
        print(tag,receipt["sentences"],receipt["vocabulary"],"words and state checked")


if __name__=="__main__":
    check()
