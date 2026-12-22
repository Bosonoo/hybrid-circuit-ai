"""Small gates with known causes, ties and a refusal. No writer files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import misgiving_scores as m


def run():
    high=(1.,-2.,.94,.9,.01,.85,.01)
    low=(-4.,1.,.1,.02,.1,.05,2.)
    a=(high,.9,0)
    b=(low,.1,1)
    expected={"live":(0,0),"sham":(0,0),"distribution":(1,0),
              "agreement":(0,1),"both":(1,1),"never":(0,0),"always":(1,1)}
    w=[0.]*16
    w[-1]=.5
    for mode,(conf,agree) in expected.items():
        w[2],w[7]=-1.,0.
        assert m.alter(mode,a,b,w)[0]==conf
        w[2],w[7]=0.,-1.
        assert m.alter(mode,a,b,w)[0]==agree
        assert m.alter(mode,b,a,w)[0]==int(mode=="always")
        # Request and permission stay on the receiving side.
        w[0],w[1],w[7]=1.,-1.,0.
        assert m.alter(mode,a,b,w)[0]==int(mode!="never")
        w[0]=w[1]=0.
    w[-1]=0.
    assert m.alter("sham",a,b,w)==(0,0.)
    w[8+2]=1.
    assert abs(m.alter("distribution",a,b,w)[1]-.09)<1.e-12
    assert abs(m.alter("agreement",a,b,w)[1]-.094)<1.e-12
    assert abs(m.alter("both",a,b,w)[1]-.01)<1.e-12
    x=dict(peak=.6,gap=.1,entropy=2.,match=.3,level=.99,valid=1,distinct=1,ack=1,
           never_correct=0,always_correct=1)
    y=dict(x,peak=.7,match=.1,level=.99-1.e-11,never_correct=1,always_correct=0)
    u=m.pair(x,y)
    assert u["disagree"]==-1 and u["low_peak"]==1 and u["drive"]==0 and u["unequal"]==1
    assert m.pair(y,x)["disagree"]==u["disagree"]
    assert m.pair(x,x)["unequal"]==m.pair(dict(y,ack=0),x)["unequal"]==0
    if "--public" in sys.argv:
        m.check()
    print("MISGIVING fixtures passed")


if __name__=="__main__":
    run()
