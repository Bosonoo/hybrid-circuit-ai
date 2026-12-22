"""MIDCLAUSE. Causality, boundary placement, holdout identity and controls."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midclause_run as r
from midclause_run import c,m

def mechanics():
    cmap=torch.tensor([0,1,0,26,1])
    p=torch.tensor([[.05,.01,.12,.82,0]],dtype=torch.float64)
    q=c.projection(p,cmap)
    assert abs(q[0,0]-.17)<1.e-10 and abs(q.sum()-.18)<1.e-10
    x=np.zeros((5,26))
    x[:,0]=[.3,.1,.3,.3,.3]
    x[:,1]=[0,0,.001,.002,0]
    contacts=np.array([[.2,.9],[.03,.2],[.4,.1],[.04,.1],[.5,.1]])
    def flags(mode,forc=x):
        return c.compare(np.ones(5,dtype=int),forc,c.histories(forc),contacts,mode).astype(int).tolist()
    assert flags("both")==[1,0,1,0,0]
    assert flags("lag")==[0,1,0,1,0]
    assert flags("fixed")==[1,1,1,1,0]
    assert flags("never")==[0]*5 and flags("forecast")==[1,0,1,0,1]
    assert flags("rotated")==[0,0,1,0,1]
    copy=x.copy()
    copy[3:]=.001
    for mode in c.ARMS:
        assert flags(mode)[:3]==flags(mode,copy)[:3]
    fake={0:"Ol",1:"er",2:"a",3:" saw",4:" N",5:"il"}
    assert r.trace(list(fake),"Olera saw Nil",lambda ids:fake[ids[0]])==[(1,0,14),(3,4,13)]
    assert c.histories(x[:0]).shape==(0,26)


def archived(a="onceballadlarge",i=1):
    class Reader:
        codec=r.old.Tokenizer.from_file(str(r.H/"v2books/edition1/alphabet.json"))
        def tokens(self,text):return [t+8 for t in self.codec.encode(text).ids]
        def decode(self,ids):return self.codec.decode([t-8 for t in ids])
    reader=Reader()
    wire=c.wiring(reader.decode)
    assert int((wire!=26).sum())==366
    r.spec(a,i)
    for v in m.HELD:
        p=r.origin(a,i)
        rows=r.parent.panel(m.rc.alphabet(),p,reader.codec,v)
        docs,_,rec=r.old.verify(p,v,r.take)
        names=[[r.old.named(v,t,b) for t,b in zip(r.old.cases(v),draw,strict=True)] for draw in docs]
        for d,drawer in enumerate(docs):
            for j,b in enumerate(drawer):
                info,z=rows[d*r.g.N+j]
                x=r.arrange(reader,b,v,z,names[d][j],names[1-d][j],j)
                if x["point"]>=0:
                    assert x["point"]<rec["replay"][d]["steps"]
                for k in c.ARMS:
                    found=c.count(k,z,x["letters"],np.zeros((z["pulses"],26)),x["alternate"],
                         np.zeros(26),np.zeros((len(x["mid"]),26)),x["starts"])
                    assert found["alarm"]==0 or k=="fixed"


if __name__=="__main__":
    mechanics()
    print("causal locks passed")
    if "--archive" in sys.argv:
        archived()
        print("archived word and piece clocks agree")
