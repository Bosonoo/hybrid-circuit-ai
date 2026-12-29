"""PAIRWORK. Recompute fixed message currents after changing practice order."""
from pathlib import Path
import sys,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as course
import openhouse_intake as parent
from openhouse_intake import (N,SLOTS,STEPS,setup,torch,t,Lexicon,identity,pin,sha,save,verify,check,
                            seal,stimuli,currents,targets,hear,BLOCK,batches,fingerprint)

import pairwork_cases as study
import worksheet_intake as base

ROOT="v2pairwork30"
PINS=("009dc3b4ec8b8ae3ac04b90923bb2c8a76f1d8419bae067b502834f4e44938b1",
      "60c15478833139cbb9582fb77c95b6835c5aa38f778c6edf933a063e1f8809f4",
      "84a5ee774f3b3eaa7cd7ca69b025b04e11379e1901652f62b04305a19509a418")


def folder(h,i):
    assert h.is_dir() and h.resolve()==h and i in (1,2,3)
    root=h/ROOT/str(i)
    assert root.resolve()==root and not any((d/".git").exists() for d in (root,*root.parents))
    root.mkdir(parents=True,exist_ok=True)
    return root



def get_parent(h,i):
    actor,src=parent.get_parent(h,i)
    return actor,dict(seed=i,pack=src["pack"],parent=src["parent"],intake=src["input"],
             input=sha(Path(__file__)),design=sha(Path(study.__file__)),original=sha(Path(course.__file__)),course=PINS[i-1])


def domain(batch,blocks):
    # Supervision only. The operating circuit receives no class flag.
    x,y,g,links=blocks
    a,b=torch.where(y>=0)
    types=torch.tensor([[course.DOMAINS.index(r[2]) for r in row]+[-1]*(SLOTS-len(row)) for row in batch])
    labels=types[a,links[a,b]]
    assert set(labels.tolist())==set(range(4))
    return labels


def intake(h,i):
    t0=time.monotonic()
    d=folder(h,i)
    check(d,t0,160*2**20)
    model,cfg=get_parent(h,i)
    author=model.author
    lex=Lexicon(h,i)
    assert author.lex.legal==lex.legal
    if (d/"cache.json").exists():
        assert verify(d/"cache.json")["cfg"]==cfg
        assert sum(1 for _ in batches(d,cfg))==STEPS
        return
    old=base.folder(h,i)
    unchanged=verify(old/"cache.json")["cfg"]
    assert unchanged["parent"]==cfg["parent"] and unchanged["course"]==base.PINS[i-1]
    previous=iter(batches(old,unchanged))
    deny={x for u in t.cases.deck() for x in u}
    stream=hashlib.sha256()
    records=[]
    sizes=[]
    slabs=[]
    started=time.monotonic()
    maxdiff=0.
    neighbour=[]
    for j in range(1,STEPS+1):
        batch=study.lesson(i,j,'early')
        blocks,marker=targets(batch,lex)
        row0=next(previous)
        original=study.lesson(i,j,'again')
        oldblocks,original_id=targets(original,lex)
        assert row0[0]==original_id and marker!=original_id
        assert all(torch.equal(x,y) for x,y in zip(row0[1:5],oldblocks,strict=True))
        for x,y in zip(blocks[:3],oldblocks[:3],strict=True):
            assert torch.equal(x.sort(dim=1).values,y.sort(dim=1).values)
        assert torch.equal(domain(batch,blocks).sort().values,row0[-1].sort().values)
        text=stimuli(batch)
        assert not any(s in deny for u in text for s in u)
        stream.update(marker.encode())
        effect=currents(author,text)
        assert all(torch.isfinite(v).all()for v in effect)
        gaps=[]
        for oldval,now in zip(row0[5:-1],effect,strict=True):
            gaps.append(max(float((oldval[4:]-now[4:]).abs().max()),
                            float((oldval[2:4,0]-now[2:4,0]).abs().max())))
        neighbour.append(gaps)
        if max(gaps) and not any(max(z)>0 for z in neighbour[:-1]):
            print("PAIRWORK first batch extent effect",j,gaps,flush=True)
            for oldval,recomputed in zip(row0[5:-1],currents(author,stimuli(original)),strict=True):
                assert torch.equal(oldval,recomputed)
        assert max(gaps)<.01,(j,gaps)
        if j<=3 or j in (100,320,640):
            outside=[[tuple([v[0],"unused",None,None,None])for v in row]for row in batch]
            assert stimuli(outside)==text
            shift=[v[:2]+w[2:] for v,w in zip(text,text[::-1],strict=True)]
            for v,w in zip(effect,currents(author,shift),strict=True):
                assert torch.equal(v[:,:2],w[:,:2])
            one=currents(author,text[:1])
            for v,w in zip(effect,one,strict=True):
                delta=float((v[:1]-w).abs().max())
                assert delta<.01,(j,delta)
                maxdiff=max(maxdiff,delta)
            for u in text:
                assert all(tuple(author.lex.ids(s))==lex.ids(s) for s in u)
        # Variable lengths elsewhere can change reductions in a batch. Use
        # the identical cached values when every earlier input is identical.
        for oldval,now in zip(row0[5:-1],effect,strict=True):
            now[4:].copy_(oldval[4:])
            now[2:4,0].copy_(oldval[2:4,0])
            assert torch.equal(oldval[4:],now[4:])
            assert torch.equal(oldval[2:4,0],now[2:4,0])
        records.append((marker,*blocks,*effect,domain(batch,blocks)))
        sizes.append([blocks[0].numel(),int((blocks[1]>=0).sum())])
        if j%BLOCK==0:
            check(d,t0)
            p=seal(d,j//BLOCK)
            row=dict(cfg=cfg,j=j,arrays=records)
            if not p.exists():
                with p.open("xb")as f:torch.save(row,f)
            # Rebuild and compare a partial intake before reuse.
            assert p.stat().st_size<10*2**20
            val=torch.load(p,weights_only=True,map_location="cpu")
            assert val["cfg"]==cfg and val["j"]==j
            assert len(val["arrays"])==len(records)==BLOCK
            for a,b in zip(records,val["arrays"],strict=True):
                assert a[0]==b[0] and all(torch.equal(x,y)for x,y in zip(a[1:],b[1:],strict=True))
            slabs.append(sha(p))
            records=[]
            print("PAIRWORK",i,"intake",j,maxdiff,round(time.monotonic()-started,1),flush=True)
    assert stream.hexdigest()==cfg["course"]
    assert identity(model)==cfg["parent"]
    check(d,t0)
    proof=dict(cfg=cfg,files=slabs,sizes=sizes,maxdiff=maxdiff,extent=neighbour,engine=str(torch.__version__))
    save(d/"cache.json",dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t0))
    assert verify(d/"cache.json")==proof


if __name__=="__main__":
    setup()
    intake(Path(sys.argv[1]),int(sys.argv[2]))
