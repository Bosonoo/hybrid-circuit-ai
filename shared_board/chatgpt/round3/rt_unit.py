"""R3RETEACH. Grading tests with generated answers, no model evaluation."""
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_world import scene,STYLES
from rt_report import mark,misses
from rt_cell import put,BANK,ROWS


def unit():
    torch.set_num_threads(1)
    bank=torch.arange(ROWS*BANK).view(1,ROWS,BANK).expand(3,-1,-1)
    row=torch.full((3,BANK),-1)
    loc=torch.tensor([0,4,15])
    x=put(bank,row,loc)
    for i,m in enumerate(loc):
        keep=torch.arange(ROWS)!=m
        assert torch.equal(x[i,0],row[i]) and torch.equal(x[i,1:],bank[i,keep])
    t=torch.arange(16)
    for style in STYLES:
        d=scene(509,style,len(t))
        w=d.w
        def row(y,c):
            out=torch.cat((y[:,:,:1],torch.zeros_like(y[:,:,:1]),y[:,:,1:]),2)
            return dict(response=out.tolist(),change=c.int().tolist())
        bits=w.permanent.bool()
        flips=t^(bits[:,0]!=bits[:,1]).long()
        rec=dict(old=[row(w.targets[t^(1<<i),3*i:3*i+3],~bits[:,i]) for i in (0,1)],
                 visits=[row(w.targets[:,3*i:3*i+3],bits[:,i%2]) for i in (0,1,2)],
                 other=row(w.swapped_goal,bits[:,0]^w.opposed),
                 tool=row(w.targets[flips,6:9],bits[:,1]),
                 exchange=row(w.targets[t^1,6:9],~bits[:,0]))
        outcomes=mark(w,rec,"both")
        assert not misses({k:float(v.double().mean())*100 for k,v in outcomes.items()})
        rec["tool"]["response"][0][1][2]=50
        assert mark(w,rec,"both")["quartet"].sum()==12
        print(style,"synthetic and faulty report checked")


if __name__=="__main__":
    unit()
