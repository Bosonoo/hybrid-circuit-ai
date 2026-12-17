"""R3SAMPLE. Replay stopping policies on shared observations.

Examiner-only continuation to six looks. Each action depends on the
first accepted prefix, with a separate real single-stream early exit.
"""
from pathlib import Path
import argparse
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sample_cell import (TAGS,ARMS,FITS,CODE,STATE,OUT,LOOKS,get,stop,read,reply_ids,
                         numeric,fingerprint,checksum,store,pair,fork,look)
from sample_world import make_case,gallery,N,STYLES,SALTS
from find_exam import prefix,reach


def compact(st,idx):
    # Every other live field is unchanged across the optical visits.
    n=torch.arange(len(idx))
    select=lambda name:torch.stack([getattr(s,name) for s in st],1)[n,idx]
    return st[0]._replace(aim=select("aim"),tired=select("tired"),best=select("best"))


def policy(net,states,hand,mode):
    n=len(hand)
    blank=torch.full((n,),-1)
    b=torch.arange(n)
    out=[read(net,st,blank,mode) for st in states]
    actions,prob,change,forecast,latent=[torch.stack(x,1) for x in zip(*out,strict=True)]
    available=torch.stack([stop(v[1],v[2],j+1,mode) for j,v in enumerate(out)],1)
    assert available[:,-1].all()
    t=available.long().argmax(1)
    st=compact(states,t)
    decision=actions[b,t]
    # A second calculation on the selected state has no access to
    # any unchosen look. Only the examiner checks agreement.
    again=read(net,st,blank,mode)[0]
    assert torch.equal(again,decision)
    y=reach(st,hand,decision)
    terms=reply_ids(st)
    branches=[]
    for u in range(2):
        s=fork(st)
        command=read(net,s,terms[:,u],mode)[0]
        branches.append(reach(s,hand,command))
    mean=((forecast[:,:-1]-latent[:,-1:])**2).mean()
    outputs=dict(ready=y,after=branches,steps=(t+1).tolist(),peaks=pair(st).int().tolist(),
                 forecast=float(mean),state=fingerprint(numeric(st)))
    if mode in FITS or mode=="blind":
        outputs.update(prob=prob.tolist(),delta=change.tolist())
    return outputs


def sample(net,st,frame,results,row):
    split=lambda x:x[row:row+1].clone()
    q=type(st)(type(st.sensory)(*(split(v) for v in st.sensory)),*(split(v) for v in st[1:]))
    state,action,k=look(net,q,split(frame))
    same=(results["steps"][row]==k and results["ready"]["code"][row]==int(action[0])
          and pair(state)[0].int().tolist()==results["peaks"][row])
    return dict(row=row,steps=k,action=int(action[0]),same=int(same))


@torch.inference_mode()
def examine(tag):
    start=int(time.time())
    models={m:get(tag,m) for m in FITS}
    proof=lambda:{m:checksum(v) for m,v in models.items()}
    before=proof()
    net=models["future"]
    data=[]
    for s in SALTS:
        d,examples,film=make_case(s)
        st,words,change=prefix(net,d,examples,film)
        key=fingerprint(numeric(st))
        trials=[]
        for j,k in enumerate(STYLES):
            pages=[gallery(d.w,s,k,t) for t in range(3)]
            if k in ("alias","crowd"):
                # All counts produce the very same coarse screen.
                from guide_world import reduce,dims
                coarse=[reduce(dims(p.pixels)) for p in pages]
                assert torch.equal(coarse[0],coarse[1]) and torch.equal(coarse[1],coarse[2])
            for t,page in enumerate(pages):
                v=net.orient(st,page.pixels,"forward")
                visits=[]
                path=[]
                for _ in range(LOOKS):
                    v,c,p,q,m=net.glance(v,page.pixels)
                    visits.append(v)
                    path.append(torch.cat((c,p,q[:,None],m[:,None]),1))
                recorded={a:policy(models.get(a,net),visits,page.start,a) for a in ARMS}
                controls=[sample(net,st,page.pixels,recorded["future"],(s+j*21+t*11+u*37)%N)
                          for u in range(3)]
                trials.append(dict(style=k,turn=t,page=page.proof(),arms=recorded,
                                    path=torch.stack(path,1).tolist(),controls=controls))
            print(tag,s,k,int(time.time())-start,flush=True)
        assert key==fingerprint(numeric(st))
        data.append(dict(salt=s,world=d.proof(),extra=fingerprint((*examples[0],*examples[1],film)),
                  query=key,trials=trials,words=words.tolist(),change=change.int().tolist(),
                  bytes=sum(x[0].numel()*x.element_size() for x in numeric(st))))
    assert proof()==before
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,models=before,started=start,ended=int(time.time()),
                                          data=data))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for tag in p.parse_args().jobs:
        examine(tag)
