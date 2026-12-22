"""MIDCLAUSER. Rival alignment, causal challenge paths and the positional shortcut."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclauser_cell as c


def run():
    h=c.blank()
    a=c.step(h,"Alba")
    b=c.step(h,"Bela")
    d=c.step(h,"here")
    common=c.step(a,"here")
    assert h.early.sum()==0 and a.early[0]==1 and b.early[1]==1 and common.recent.sum()==0
    for _ in range(1300):
        a=c.step(a,"Bela")
        d=c.step(d,"Bela")
    assert a.early[0]>=2/3 and a.early[1]<=1/3 and np.max(d.early)<=1/3
    z=np.zeros((1,26))
    z[0,0]=.5
    x=np.array([1])
    def mark(y,k="earlier"):
        return int(c.compare(x,z,z,np.zeros((1,2)),k,[y])[0])
    assert mark(a) and not mark(b) and not mark(d) and mark(d,"both")
    assert not mark(common,"recent") and not mark(a,"turned")
    assert len(c.walk(c.blank(),"Alba and Bela met Don")[0])==2
    assert len(c.walk(a,"Alba and Bela met Don")[0])==3
    for phrase in c.old.NEW:
        extra,_=c.walk(common,phrase)
        test=dict(eligible=1,point=0,n=61,positions=np.array([59]),normal=np.zeros((1,2)),
                  sites=np.zeros((4,2)),intermediate=np.zeros((len(extra),2)))
        obs=c.count("earlier",test,np.array([0]),z,1,np.zeros(26),np.zeros((len(extra),26)),
           np.ones(len(extra),int),[common],b,phrase)
        assert obs["hit"]==obs["suppressed"]==obs["net"]==1
        assert obs["calls"]==obs["decoy"]==obs["prior"]==0
    print("MIDCLAUSER passed")


if __name__=="__main__":
    run()
