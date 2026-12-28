"""HAWSER. Identical preceding messages in each lane independently, never across lanes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hawser_run import PAIRS,deck,visit,torch,merge,CROSS


def run():
    differs=[]
    for a,b in PAIRS:
        for k in range(4,8):
            pair=[]
            for p in (a,b):
                batch=deck()[12*k:12*k+12]
                steps=list(zip(*(visit(t,p)[0]for t in batch),strict=True))
                path=steps[:-1]
                pair.append((steps[-1],tuple(tuple(sorted(v))for v in zip(*path,strict=True)),sorted(path)))
            assert pair[0][:2]==pair[1][:2]
            if pair[0][2]!=pair[1][2]:differs.append((a,k))
    assert differs==[("scatter",k)for k in range(4,8)]
    states=tuple(tuple(torch.full((12,4),4*j+i)for i in range(4))for j in (0,1))
    for w,a in CROSS.values():
        new=merge(states,w,a)
        for i,x in enumerate(new):
            src=states[a if i else w][i]
            assert x.equal(src)and x.data_ptr()!=src.data_ptr()
    print("HAWSER verified all lane histories, crossed data and isolated tensors",differs)


if __name__=="__main__":run()
