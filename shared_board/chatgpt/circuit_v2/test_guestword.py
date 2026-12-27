"""GUESTWORD. Independently check which evidence the invitation affects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestword_cases as c
from guestword_cell import torch,ADDR,ADDED,m,compete


def main():
    c.check()
    torch.set_num_threads(1)
    torch.manual_seed(18753)
    keys=torch.eye(ADDR)[:4].repeat(5,1,1)
    text=torch.randn(5,4,ADDED)
    valid=torch.ones(5,4,dtype=torch.bool)
    valid[:,3]=False
    memory=torch.zeros(5,ADDR,m.VALUE)
    memory[:,0,:ADDR]=1.
    memory[:,3,:ADDR]=1.
    memory[4,1,:ADDR]=1.
    query=keys[:,1]
    invite=torch.tensor([[0.],[1.],[.125],[.875],[0.]])
    def get(method):
        return compete(keys,text,valid,query,memory,method,invite)
    for a in c.METHODS:
        address,spell,w,power=get(a)
        assert address.shape==(5,ADDR)and spell.shape==(5,ADDED)
        assert w[:,3].count_nonzero()==0 and w[4,1]>.999
    assert get("invite")[2].argmax(1).tolist()==[1,0,1,0,1]
    assert get("opposite")[2].argmax(1).tolist()==[0,1,0,1,1]
    for k in range(4):
        assert torch.equal(get("invite")[k][0],get("none")[k][0])
        assert torch.equal(get("invite")[k][1],get("both")[k][1])
    print("GUESTWORD invitation and padding verified")


if __name__=="__main__":main()
