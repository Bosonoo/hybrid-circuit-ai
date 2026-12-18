"""Address competition under interference, independent of eye and permission."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from alias_memory import ROWS,SIZE,address,association,inspect
import alias_school as school
import assembly
import checkpoint as ck
from local_word import Field,decode
from paper_window import Pad
from trainer import now
from visit_full import fp
from weave import replay


BANKS=(school.STRESS,14530889,14550907)
AT=(1,2,4,8,16,17,32,64)
N=128


def deck(net,salt):
    words=school.invented(salt,N*65,"stress")
    pad=Pad("cpu")
    key=torch.cat([address(replay(net,pad,words[i:i+256])) for i in range(0,len(words),256)])
    assert torch.allclose(key.norm(dim=-1),torch.ones(len(key)))
    bits=(key>0).long() @ (1<<torch.arange(ROWS))
    seen={}
    collisions=[]
    for j,m in enumerate(bits.tolist()):
        if m in seen:
            i=seen[m]
            assert torch.equal(key[i],key[j])
            collisions.append([words[i],words[j]])
        else:
            seen[m]=j
    light=torch.from_numpy(school.ui.colour.SWATCH).float()/255.
    idx=torch.randint(10,(65,N),generator=torch.Generator().manual_seed(salt))
    return key.reshape(65,N,ROWS),light[idx],light[(idx[0]+3)%10],collisions


def many(w,key):
    score=torch.bmm(key,w)
    fit=(score[...,:ROWS]*key).sum(-1,keepdim=True)
    return decode(score,fit>=.70,fit)


def judge(w,key,rgb,field):
    seen,light,_,_=(field.many if field else many)(w,key)
    good=(light-rgb).norm(dim=-1)<.10
    known=seen[...,0]
    return dict(n=good.numel(),recognised=int(known.sum()),correct=int((good&known).sum()),
                false=int((~good&known).sum()))


def trial(keys,colour,other,field):
    yes=torch.ones(N,1,dtype=torch.bool)
    no=~yes
    first=keys[0]
    init=field.empty(first) if field else first.new_zeros(N,ROWS,SIZE)
    w=init
    def write(v,k,rgb):
        return field.acquire(v,k,rgb,yes,no) if field else association(v,k,rgb,yes)
    def query(v,i):
        return field.acquire(v,keys[i],colour[i],no,yes) if field else v
    panels=[]
    for t in range(1,65):
        # Use the first two meanings before each further deposition.
        if t>=3:
            w=query(query(w,0),1)
        w=write(w,keys[t-1],colour[t-1])
        if t not in AT:
            continue
        k=keys[:t].transpose(0,1).contiguous()
        y=colour[:t].transpose(0,1).contiguous()
        edited=write(w,first,other)
        three=write(write(w,first,colour[0]),first,colour[0])
        donor=write(init,first,other)
        if field:
            inactive=field.acquire(w,first,other,no,no)
            invalid=field.acquire(w,first*0.,other,no,yes)
            # A use may change usage, never the key or value.
            assert torch.equal(inactive,w) and torch.equal(invalid,w)
            assert torch.equal(query(w,0)[:,:field.n],w[:,:field.n])
            assert torch.equal(w[:,field.n+1:],init[:,field.n+1:])
            point=field.response(w,first)
            batch=field.many(w,k)
            for a,b in zip(point,batch,strict=True):
                assert torch.allclose(a,b[:,0],atol=1.e-6)
        else:
            assert torch.equal(association(w,first,other,no),w)
            point=inspect(w,first)
            for a,b in zip(point,many(w,k),strict=True):
                assert torch.allclose(a,b[:,0],atol=2.e-6)
        assert w.isfinite().all() and w.abs().max()<=1.
        test=lambda v,p,q:judge(v,p,q,field)
        rows=dict(earliest=test(w,k[:,:1],y[:,:1]),latest=test(w,k[:,-1:],y[:,-1:]),
                used=test(w,k[:,:2],y[:,:2]),all=test(w,k,y),
                edited=test(edited,k[:,:1],other[:,None]),stale=test(edited,k[:,:1],y[:,:1]),
                never=test(w,keys[-1][:,None],colour[-1][:,None]),
                blank=test(init,k[:,:1],y[:,:1]),swapped=test(donor,k[:,:1],other[:,None]),
                after_three=test(three,k[:,:1],y[:,:1]))
        if t>1:
            rows.update(other=test(edited,k[:,1:],y[:,1:]),last_after=test(edited,k[:,-1:],y[:,-1:]))
        if t>2:
            rows["unused"]=test(w,k[:,2:],y[:,2:])
        occupied=(w[:,:field.n,:ROWS].abs().sum(2)>0).sum(1) if field else None
        panels.append(dict(count=t,measures=rows,
                           full=int((occupied==field.n).sum()) if field else None))
    return panels


@torch.no_grad()
def check(a):
    net,meta=assembly.load(a.checkpoint,"cpu")
    assert meta["config"]["stage"]=="rehearse_alias"
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),n=N,
          capacity=a.capacity,origins=BANKS,os_input=False,usd=0,direct=True,privileged=True)
    if a.capacity>16:
        earlier=ck.private(a.previous)
        import json
        proof=json.loads((earlier/"local.json").read_bytes())
        assert proof["capacity"]==16 and proof["digest"]==info["digest"]
        for q in proof["panels"]:
            if q["mode"]=="chrono95" and q["count"]==17:
                assert q["full"]>0 and q["measures"]["earliest"]["correct"]<N
        assert len([q for q in proof["panels"] if q["mode"]=="chrono95" and q["count"]==17])==len(BANKS)
        info["earlier"]=a.previous
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    rows=[]
    all_collisions=[]
    for salt in BANKS:
        k,y,z,collisions=deck(net,salt)
        all_collisions.append(dict(origin=salt,n=len(collisions),pair=collisions[:1]))
        arms=[("distributed",None)] if a.capacity==16 else []
        arms+= [("protect95",Field(a.capacity,.95)),("protect70",Field(a.capacity,.70)),
                ("chrono95",Field(a.capacity,.95,False)),("chrono70",Field(a.capacity,.70,False))]
        for mode,f in arms:
            m=trial(k,y,z,f)
            print(salt,mode,[(v["count"],v["measures"]["earliest"]["correct"],
                     v["measures"]["never"]["recognised"]) for v in m],flush=True)
            rows.extend(dict(origin=salt,mode=mode,**x) for x in m)
    ck.record(root/"local.json",dict(**info,panels=rows,collisions=all_collisions))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--capacity",type=int,choices=[16,64],default=16)
    cli.add_argument("--previous")
    check(cli.parse_args())
