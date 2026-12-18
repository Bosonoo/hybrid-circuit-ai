"""Direct spelling contacts. Challenge every duplicate, in both orders."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school as school
import assembly
import checkpoint as ck
from compete import BANKS,N,judge
from local_word import Field
from paper_window import Pad
from trainer import now
from twin import Twin,contacts,unpack,ROWS
from visit_full import fp
from weave import replay


def duplicate_pairs(keys):
    records={}
    pairs=[]
    for i,value in enumerate((keys>0).byte().contiguous().numpy()):
        k=value.tobytes()
        members=records.setdefault(k,[])
        for j in members:
            assert torch.equal(keys[i],keys[j])
            pairs.append((i,j))
        members.append(i)
    return pairs


def orthography(allkeys,field,pairs):
    if not pairs:
        return dict(n=0)
    a,b=torch.tensor(pairs+[(j,i) for i,j in pairs]).T
    n=len(a)
    x,y=allkeys[a],allkeys[b]
    yes=torch.ones(n,1,dtype=torch.bool)
    no=~yes
    one,two,three=(torch.full((n,3),v) for v in (.10,.50,.90))
    init=field.empty(x)
    left=field.acquire(init,x,one,yes,no)
    assert torch.equal(left,field.acquire(left,y,two,no,no))
    both=field.acquire(left,y,two,yes,no)
    fixed=field.acquire(both,x,three,yes,no)

    def right(w,key,c):
        ok,value,_,_=field.response(w,key)
        return int((ok[:,0]&((value-c).norm(dim=1)<.10)).sum())
    return dict(n=n,before=right(left,x,one),confused=int(field.response(left,y)[0].sum()),
                old=right(both,x,one),new=right(both,y,two),
                corrected=right(fixed,x,three),unrelated=right(fixed,y,two))


def capacity(k,pigment,alt,field):
    yes=torch.ones(N,1,dtype=torch.bool)
    no=~yes
    first=k[0]
    zero=field.empty(first)
    w=zero
    out=[]
    for t in range(1,65):
        if t>2:
            before=w
            for item in (0,1):
                w=field.acquire(w,k[item],pigment[item],no,yes)
            if isinstance(field,Twin):
                assert torch.equal(unpack(before)[0],unpack(w)[0])
                assert torch.equal(unpack(before)[2],unpack(w)[2])
            else:
                assert torch.equal(before[:,:field.n],w[:,:field.n])
        w=field.acquire(w,k[t-1],pigment[t-1],yes,no)
        if t not in (1,8,16,17,32,64):
            continue
        assert w.abs().max()<=1. and torch.equal(w,field.acquire(w,first,alt,no,no))
        assert torch.equal(w,field.acquire(w,first*0.,alt,no,yes))
        q=k[:t].transpose(0,1)
        v=pigment[:t].transpose(0,1)
        for a,b in zip(field.response(w,first),field.many(w,q),strict=True):
            assert torch.allclose(a,b[:,0],atol=1.e-6)
        replaced=field.acquire(w,first,alt,yes,no)

        def score(state,keys,light):
            return judge(state,keys,light,field)
        stats=dict(first=score(w,q[:,:1],v[:,:1]),last=score(w,q[:,-1:],v[:,-1:]),
                   all=score(w,q,v),used=score(w,q[:,:2],v[:,:2]),
                   unknown=score(w,k[-1][:,None],pigment[-1][:,None]),
                   replaced=score(replaced,q[:,:1],alt[:,None]),
                   erased=score(zero,q[:,:1],v[:,:1]))
        if t>1:
            stats["unrelated"]=score(replaced,q[:,1:],v[:,1:])
        out.append(dict(count=t,**stats))
    return out


@torch.no_grad()
def check(a):
    net,_=assembly.load(a.checkpoint,"cpu")
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    banks=BANKS+(14571137,14591141)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
              origins=banks,os_input=False,usd=0,direct=True,privileged=True)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    pad=Pad("cpu")
    swatch=torch.from_numpy(school.ui.colour.SWATCH).float()/255.
    output=[]
    for salt in banks:
        words=school.invented(salt,N*65,"stress")
        idx=torch.randint(10,(65,N),generator=torch.Generator().manual_seed(salt))
        pigment=swatch[idx]
        other=swatch[(idx[0]+3)%10]
        x=torch.cat([contacts(replay(net,pad,words[j:j+256])) for j in range(0,len(words),256)])
        pairs=duplicate_pairs(x[:,:ROWS])
        union=sorted(set(pairs+duplicate_pairs(x)))
        for field,key in ((Field(),x[:,:ROWS]),(Twin(),x)):
            results=orthography(key,field,union)
            stats=capacity(key.reshape(65,N,-1),pigment,other,field)
            count=len(duplicate_pairs(key))
            print(salt,key.shape[-1],count,results,flush=True)
            output.append(dict(origin=salt,fresh=salt not in BANKS,width=key.shape[-1],collisions=count,
                      example=[words[i] for i in union[0]] if union else [],
                      adversarial=results,capacity=stats))
    ck.record(root/"twin.json",dict(**info,rows=output))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    check(p.parse_args())
