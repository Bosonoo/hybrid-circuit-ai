"""HALYARD. Pack the exact historical layout and check all swaps mechanically."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from halyard_run import torch,WIDTHS,CROSS,ALL,NAMES,merge,components,LAYOUT
from halyard_counts import CROSS as verify
from seafold_read import pack


def trial():
    assert CROSS==verify and len(CROSS)==len(set(CROSS.values()))==14
    assert sum(WIDTHS)==28357
    seq=tuple(tuple(torch.full((2,x),float(j+1))for x in p)for j,p in enumerate(LAYOUT))
    data=pack(seq)
    base=(data,torch.zeros(2,6),torch.ones(2,5),torch.full((2,4),2.))
    donor=tuple(x+20. for x in base)
    for name,v,group in zip(NAMES,components(base),(0,12,13,14,15),strict=True):
        assert v[0,0].item()==float(group+1),name
    assert torch.equal(components(base)[0][:,-1],torch.full((2,),12.))
    for a,m in CROSS.items():
        b=merge((base,donor),m)
        assert all(x.equal(y)for x,y in zip(b[1:],base[1:],strict=True))
        assert all(x.data_ptr()!=u.data_ptr()and y.data_ptr()!=u.data_ptr()
                   for x,y,u in zip(base,donor,b,strict=True))
        assert (merge((base,donor),ALL^m)[0]+b[0]).equal(base[0]+donor[0])
        assert torch.equal(b[0],merge((donor,base),ALL^m)[0])
        fields=components(b)
        for j,(u,v)in enumerate(zip(components(base),components(donor),strict=True)):
            assert fields[j].equal(v if m&(1<<j)else u)
    print("HALYARD",len(CROSS),"cross checks",WIDTHS)


if __name__=="__main__":trial()
