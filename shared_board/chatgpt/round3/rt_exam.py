"""R3RETEACH. Run one stream. All interventions act on independent copies."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_cell import Relearn,ARMS
from rt_world import CODE,STYLES,SALTS,NOISE,scene,Packet
from lex_cell import (store,load,checksum,restored,think,message,run_three,TAGS,
                      OUT,numeric,fingerprint)
from lex_exam import triple


def present(net,st,p,film):
    before=st.conductance
    v,x,c,edit,_,_=net.observe(p,st,film)
    assert not edit.any() and torch.equal(v.conductance,before) and torch.equal(st.charge,v.charge)
    return v


def teaching(net,d,st,u):
    w=d.w
    t=torch.arange(len(st.lessons))
    ix=d.late[:,u]
    grab=lambda q:Packet(*(z[t,q][:,None] for z in w.events))
    rival=1+10*u-ix
    st=present(net,st,grab(rival),w.films[t,rival])
    a=w.films[t^(1<<u),ix]
    b=w.films[t,ix]
    assert torch.equal(a[:,:4],b[:,:4])
    assert (a[:,4]!=b[:,4]).any(-1).all()
    st=present(net,st,grab(ix),a)
    old=triple(net,w,restored(st),u)[1]
    st=present(net,st,grab(ix),b)
    return st,old


def other_tool(w):
    a=w.films.clone()
    a[:,10,0]=a[:,7,0]
    assert a[:,10,0].ne(w.films[:,10,0]).any(-1).all()
    return w._replace(films=a)


def stream(net,d,base,length):
    w=d.w
    st=restored(base)
    early=[]
    post=[]
    for j in (0,1):
        st,y=teaching(net,d,st,j)
        early.append(y)
        if j==0:
            alternative=triple(net,w,restored(st),0,True)[1]
        st,rec=triple(net,w,st,j)
        post.append(rec)
    for i in range(length):
        st=present(net,st,message(d.extras,i),d.film[:,i])
    st=think(st,32)
    key=fingerprint(numeric(st))
    opposite=triple(net,other_tool(w),restored(st),2)[1]
    exchange=None
    if net.rule=="both":
        mate=torch.arange(len(w.targets))^1
        changed=restored(st)._replace(lessons=st.lessons[mate])
        exchange=triple(net,w,changed,2)[1]
    assert key==fingerprint(numeric(st))
    live=st.lessons[:,:,-1].gt(.4).sum(1)
    st,y=triple(net,w,st,2)
    post.append(y)
    return dict(old=early,other=alternative,visits=post,tool=opposite,exchange=exchange,
                active=live.tolist(),state=key,bytes=sum(v[0].numel()*v.element_size() for v in numeric(st)))


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    models={a:Relearn(tag,a) for a in ARMS}
    proof=lambda:{a:checksum(m) for a,m in models.items()}
    orig=proof()
    assert len(set(orig.values()))==1
    panels=[]
    for s in SALTS:
        for kind in STYLES:
            d=scene(s,kind)
            # All four arms are identical before the first lesson.
            base=models["fifo"].observe(d.w.intro)
            initial=fingerprint(numeric(base))
            count=0 if kind=="short" else NOISE
            arms={a:stream(m,d,base,count) for a,m in models.items()}
            assert fingerprint(numeric(base))==initial
            panels.append(dict(salt=s,style=kind,proof=d.proof(),prefix=initial,arms=arms))
            print(tag,s,kind,int(time.time())-start,flush=True)
    assert proof()==orig
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=start,ended=int(time.time()),
            models=orig,panels=panels))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for t in p.parse_args().jobs:
        examine(t)
