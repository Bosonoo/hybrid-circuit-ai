"""TWINCLAUSE. Check the actual tokenizer, state groups and paired grades on CPU."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import torch
import twinclause_run as r
from twinclause_run import cases as c
from scriptorium_data import ALPHABET,sha


def check(h):
    assert c.lock()==r.LOCK
    path=h/"v2books/edition1/alphabet.json"
    assert sha(path)==ALPHABET
    codec=Tokenizer.from_file(str(path))
    for u in c.FORMS:
        r.encode(lambda s:[8+x for x in codec.encode(s).ids],u)
    def x(s):
        return {"success":s,"reply":str(s)}
    assert c.compare(x(1),x(0),x(0),x(1))["flip"]
    assert not c.compare(x(1),x(1),x(0),x(1))["flip"]
    assert c.compare(x(1),x(1),x(0),x(1))["both_lost"]
    for a in r.old.PARENTS:
        s=[[1],[1],[128],[120]]
        if a=="onceballadlarge":
            s=s[:2]+[[6144,1],[6144,32]]+s[2:]
        f=lambda n:tuple(tuple(torch.full((c.N,q),n) for q in widths) for widths in s)
        u,v=f(0),f(1)
        for k in c.arms(a):
            tx=r.cross(u,v,k,a)
            rev=r.cross(v,u,k,a)
            for j,(w,z) in enumerate(zip(tx,rev,strict=True)):
                assert all(torch.all(b+e==1) and b.data_ptr()!=u[j][q].data_ptr()
                           for q,(b,e) in enumerate(zip(w,z,strict=True)))
            if k=="core":
                assert tx[0][0][0,0]==1 and tx[-2][0][0,0]==0
            if k=="rivet":
                assert tx[-4][0][0,0]==1 and tx[-3][0][0,0]==0
        events={}
        for panel in c.PANELS:
            u,k,o=panel
            by={}
            for level in c.arms(a):
                fwd=1-o if level=="full" else o
                marks=[]
                for j in range(c.N):
                    job,item=c.facts(j)
                    sentence="Yara, the "+job+", found a "+item+"."
                    text=sentence if k=="story" else {"job":job,"item":item}[k]
                    response=dict(text=text,ids=[9],blocked=0,reason="end")
                    marks.append(c.grade(panel,j,response))
                row=dict(marks=marks,changed=fwd,initial=fwd,final=fwd,transcript=fwd,
                          count=1,input=o,account=o,donor=1-o,request=o)
                by[level]=[dict(row,draw=d) for d in range(2)]
            events[c.title(panel)]=by
        z,t=c.summarize(events,a)
        assert z["decision"]["passed"]==1 and sum(x["flip"] for x in t)==0
        assert len(t)==12*24*len(c.arms(a))
    print("checked vocabulary, ordered pairs, controls and all gates",flush=True)


if __name__=="__main__":
    check(Path(sys.argv[1]))
