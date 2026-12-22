"""Synthetic and optional source checks. Exercise the full branch point before a real rollout."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickliver_run as r
import torch
import numpy as np
from wickliver_cell import first,segment,key,pressure,deposit
from wick import potentials,WIDTH,practice,contact_order
from wicklive_cases import checks,compare,WIRES,PANELS,ALL
from midstream_run import segment as baseline

def stop():
    from wickliver_cell import conserve,TEMP,TOL
    gen=torch.Generator().manual_seed(967601)
    for scale in (1,3,13,80):
        a=torch.randn((32,WIDTH),generator=gen)*scale
        b=a-torch.rand((32,WIDTH),generator=gen)*1.6
        b[:,3]=a[:,3]
        mask=torch.rand(WIDTH,generator=gen)>.73
        mask[:4]=False
        mask[3]=True
        def posterior(s):
            return (s.double().masked_fill(~mask,-torch.inf)/TEMP).softmax(-1)
        y,goal=conserve(a,b,mask)
        z=posterior(y)
        assert (posterior(a)[:,3]-goal).abs().max()<=TOL
        assert (z[:,3]-goal).abs().max()<=TOL
        assert y[:,4:].equal(b[:,4:]) and y[:,:3].equal(b[:,:3])
        assert (posterior(conserve(a,a,mask)[0])-posterior(a)).abs().max()<=TOL


def test():
    stop()
    n=3
    scores=torch.full((n,WIDTH),-30.)
    scores[:,73]=scores[:,163]=.1
    scores[1,3]=8.
    data=((torch.ones(n,2),),)
    live=torch.tensor([True,True,False])
    mask=torch.arange(WIDTH)>=8
    mask[3]=True
    def net(y,s):
        return scores[:,None,:],((s[0][0]+y.float()/WIDTH,),)
    reader=SimpleNamespace(net=net)
    tape=torch.full((32,n),.38,dtype=torch.float64)
    p=torch.zeros(WIDTH,dtype=torch.float64)
    head=torch.full((32,n,2),73,dtype=torch.long)
    head[:,:,1]=0
    head[3:,2,0]=-1
    v=first(head)
    snap=(scores,data,live,v)
    start=key(snap)
    original,end=baseline(reader,mask,snap[:3],tape)
    both,copy=segment(reader,mask,snap,tape,p,"off")
    assert torch.equal(original,both) and r.src.key(end)==r.src.key(copy[:3])
    assert original[0,:,0].tolist()==[73,3,-1]
    assert torch.equal(copy[-1][2],v[2]) and torch.equal(copy[-1][1],v[1]*63/64)
    assert (original[1:,1:,0]==-1).all()
    for arm in WIRES:
        a,b=segment(reader,mask,snap,tape,p,arm)
        front,x=segment(reader,mask,snap,tape[:16],p,arm)
        back,y=segment(reader,mask,x,tape[16:],p,arm)
        assert torch.equal(a,torch.cat((front,back))) and key(b)==key(y) and key(snap)==start
        if arm=="prior":
            assert a[0,0,0]==163
        else:
            assert a[0,0,0]==73
    ids=[73,163,96,99,97]*10+[73]*10+[int(contact_order()[73])]*10
    s=potentials(ids,p.numpy())
    z=torch.zeros(1,WIDTH,dtype=torch.float64)
    for t,j in enumerate(ids):
        if t>=32:
            for arm,col in zip(WIRES,(0,2)):
                assert np.isclose(pressure(z,p,arm)[0,j].item(),s[t,col],atol=1e-14,rtol=0)
                assert not pressure(z,p,arm)[0,:8].any()
        z=deposit(z,torch.tensor([j]),torch.tensor([True]))
    rows={arm:[dict(screen=int(arm=="prior" and j<4),long_done=1,late=1,
                    name=1,object=1,role=1) for j in range(48)] for arm in ALL}
    assert checks(rows)["passed"]
    for j in range(3):
        rows["prior"][j]["name"]=0
    assert not checks(rows)["passed"]
    print("WICKLIVER control parity, split replay, stop, off contacts, trace, gate OK")


def source_test(h):
    rates,_,meta=practice(h,1,r.read)
    a="onceballadlarge"
    r.spec(h,a,1,meta)
    for name in PANELS:
        books,_,doc=r.src.verify(r.src.folder(h,a,1,"early","graph"),name)
        all_,costs=r.measure(name,books,{k:books for k in WIRES},rates)
        for k in ALL:
            assert costs[k]["score"]==doc["score"]
            assert all(not x["changed"] and not x["screen_loss"] for x in all_[k])
    print("WICKLIVER original receipt and 48 held controls OK")


if __name__=="__main__":
    test()
    if len(sys.argv)>1:
        source_test(Path(sys.argv[1]))
