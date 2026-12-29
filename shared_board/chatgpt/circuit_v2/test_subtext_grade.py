"""Exercise strict source switches, third-panel safety, and the two predeclared gates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_counts as sx
from subtext_counts import fresh,fc,pin
from portico_counts import useful,effects


def rows(bad):
    for j,key in enumerate(fresh.KEYS):
        y=[]
        for n in range(4):
            cells=[]
            for r,(o,m,p)in enumerate(fc.EVAL):
                q=n%2
                if (j,n,r)in bad:q=bad[j,n,r]
                cells.append([q,500,500 if q==0 else -500])
            y.append(cells)
        yield dict(panel="third",index=j,text=pin(fresh.held(*key)),readout=pin(y),**fc.masks(y),
                   **{f"p{n}_{r}_{k}":x for n,col in enumerate(y)for r,cell in enumerate(col)
                      for k,x in enumerate(cell)})


def test():
    assert len(set(fresh.KEYS))==24
    perfect=sx.third(list(rows({})))
    assert len(perfect[0])==72 and sx.accept(*perfect[:3])
    missing={}
    for j,(f,c,k)in enumerate(fresh.KEYS):
        if c!="period"or k!="conflict":continue
        for r,(o,m,p)in enumerate(fc.EVAL):
            if m==1 and not p and len(missing)<8:missing[j,1,r]=0
    assert len(missing)==8
    before=sx.third(list(rows(missing)))
    assert not sx.accept(*before[:3]) and len(before[0])==64
    q=sx.change(before,perfect)
    assert q["better"]and q["gain"]==q["removed"]==8 and not q["missed"]
    retro=sx.change(perfect,before)
    assert not retro["better"]and retro["loss"]==retro["added"]==8
    t=dict(local=before,sum=before,joint=perfect,offset=before)
    assert useful(t,True,0,2)==(1,1,1)
    assert useful(t,True,1,2)==(1,0,0)and useful(t,True,0,3)==(1,0,0)
    assert useful(t,False,0,2)==(1,1,0)and useful(dict(t,offset=perfect),True,0,0)==(0,1,0)
    detail=effects(before,perfect)
    assert detail["all_repaired"]==detail["indirect_removed"]==8 and not detail["all_introduced"]
    j,n,r=next(iter(missing))
    path=sx.third(list(rows({(j,n,r):2})))
    assert len(path[1])==1 and not sx.accept(*path[:3])
    miss=sx.third(list(rows({(j,n-1,r):1})))
    assert len(miss[2])==1151 and not sx.change(before,miss)["better"]
    print("SUBTEXT and PORTICO all 2304 decisions, shifted routes, strict paired safety and loss controls verified")


if __name__=="__main__":test()
