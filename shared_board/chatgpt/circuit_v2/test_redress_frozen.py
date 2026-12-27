"""Direct one-tick ablation controls versus independent signed serial derivation."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from redress_frozen import control,MODE,norm,torch
from redress_cell import reference
from refrain_cell import Refrain


@torch.no_grad()
def run(i):
    torch.manual_seed(939233+i)
    net=Refrain("small",fast=False).eval()
    n=12
    memory=torch.rand(n,32*192)*2-1
    owner=torch.tensor([[float(k%2)] for k in range(n)])
    tokens=torch.tensor([0,1,2,3,9,9,15,15,2020,2020,4095,4095])[:,None]
    stim=net.embedding(tokens)*math.sqrt(net.d)
    drive=torch.randn(n,1,net.d)
    old=torch.randn(n,net.d)
    args=drive,old,stim,tokens,(memory,owner)
    native,trigger,(tab,who)=net.deposit(*args)
    assert torch.equal(native[:,0],tab)and not tab[0].any()
    q=torch.tanh(net.contacts(old[:,None]))
    rate=torch.sigmoid(net.rate(drive)+net.slow)
    light=torch.tanh(.66*norm((stim+net.embedding(net.related[tokens])*math.sqrt(net.d))[...,:192]))
    words=(tokens>=8)&(who>0)
    assert words.any() and (tokens>=8).sum()>words.sum()
    key=torch.randn(n,1,net.d)
    panel=torch.randn(n,32,net.lines)
    types=torch.randn(n,1,net.lag_width)
    active=torch.ones(n,1,32)
    read_args=key,panel,types,active
    normal=net.read(*read_args)
    assert normal.abs().max()>.001
    mode=control(net)
    worst=0.
    for j,m in enumerate(MODE):
        mode.fill_(j)
        curr,cue,(last,person)=net.deposit(*args)
        assert torch.equal(person,who)and torch.equal(cue,trigger)
        if m in ("native","attenuated","corrected"):
            a=reference(memory.view(n,32,192),q,rate,light,words,tokens==0,
                        "original"if m=="native"else m).flatten(2)
            worst=max(worst,(a-curr).abs().max().item())
            assert worst<3e-7 and curr.abs().max()<=1.000001
        if m in ("native","no_rolling","sham"):
            assert torch.equal(curr,native)
        if m=="hold":
            assert torch.equal(curr[:,0],memory.masked_fill(tokens==0,0.))
        if m in ("no_rivet","neither"):
            assert not curr.any()and torch.equal(tab,last)
        else:assert torch.equal(last,curr[:,0])
        other=net.read(*read_args)
        if m in ("no_rolling","neither"):assert not other.any()
        else:assert torch.equal(other,normal)
    print("REDRESS frozen switches",i,len(MODE),"max absolute discrepancy",worst)


if __name__=="__main__":
    for i in (1,2,3):run(i)
