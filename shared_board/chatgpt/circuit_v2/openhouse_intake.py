"""OPENHOUSE. Freeze electrical inputs computed by the verified parent. No future question or reply enters."""
from pathlib import Path
import hashlib,sys,time,shutil,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_run as t
import bookcloth_cell as floor
import openhouse_cases as course
from teatime_run import hear,torch,setup,sha,pin,identity,fingerprint,save
from openhouse_cases import N,SLOTS,STEPS
from brocade_verify import Lexicon

ROOT="v2openhouse30"
BLOCK=32
PINS=("cf62eec128a08f6f8e1a054babf5149955b333c2b1473dc3e7c6366c0ed3451d",
      "6a15070066cc2eacab7b01d6dcc1649760dbdad8507c414c15f793c0de236b0a",
      "362ae0cc83f12957ad0d1860e96263555db3e56a3bf80b9afb387f54295ff208")


def folder(h,i):
    assert h.is_dir() and h.resolve()==h and i in (1,2,3)
    root=h/ROOT/str(i)
    assert root.resolve()==root and not any((d/".git").exists() for d in (root,*root.parents))
    root.mkdir(parents=True,exist_ok=True)
    return root


def check(d,t,reserve=0):
    assert time.monotonic()-t<3600
    assert shutil.disk_usage(d).free>17*2**30+reserve+16*2**20
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<210*2**20


def get_parent(h,i):
    model,receipt=hear.grouped(lambda:hear.lab.load(h,i,"returning","joint"))
    assert model.author.variant=="joint" and model.author.net.inlet.workorder=="need"
    assert not any(p.requires_grad for p in model.author.net.parameters())
    cfg=dict(seed=i,pack=receipt["sha"],parent=identity(model),course=PINS[i-1],
             input=sha(Path(__file__)),design=sha(Path(course.__file__)))
    return model,cfg


def stimuli(group):
    assert 1<=len(group) and all(1<=len(row)<=SLOTS for row in group)
    return [[line[0] for line in row]+["Blank."]*(SLOTS-len(row)) for row in group]


@torch.no_grad()
def currents(author,text):
    assert all(len(row)==SLOTS for row in text)
    net=author.net
    bank=net.floor.initial(len(text))
    old=floor.empty(bank)
    values=[]
    for lines in zip(*text,strict=True):
        seen=author.surface.lines(lines)
        bank,(sig,mode),_,old,prime,_,_,extra=author.signals(net,net.threader,bank,seen,old)
        current=author.drive(sig,seen,extra)
        # The exact scalar already emitted by pilothouse_cell.offer for this message.
        share=hear.cell.share(author.sample[0])
        assert torch.equal(share,author.sample[-1])
        values.append((sig,mode,prime,current,share))
    assert bank.shape==(len(text),64,320)
    return tuple(torch.stack(v,1) for v in zip(*values,strict=True))


def targets(batch,lex):
    rows=[lex.package(t)for t in batch]
    width=(max(len(r[0])for r in rows)+31)//32*32
    assert 0<width<=224
    x,y,g,l=[torch.tensor([v[k]+[pad]*(width-len(v[k]))for v in rows])
             for k,pad in enumerate([0,-100,-100,0])]
    assert torch.equal(x[:,1:][y[:,:-1]>=0],y[y>=0])
    assert torch.equal(y!=-100,g!=-100)
    return (x,y,g,l),pin([batch,rows])


def seal(d,m):
    f=d/f"inputs_{m:02}.pt"
    assert 1<=m<=STEPS//BLOCK and f.resolve()==f
    return f


def verify(file):
    assert file.resolve()==file
    data=json.loads(file.read_bytes())
    assert data["digest"]==pin(data["proof"])
    return data["proof"]


def intake(h,i):
    t0=time.monotonic()
    d=folder(h,i)
    check(d,t0,160*2**20)
    model,cfg=get_parent(h,i)
    author=model.author
    lex=Lexicon(h,i)
    assert author.lex.legal==lex.legal
    assert not (d/"cache.json").exists()
    deny={x for u in t.cases.deck() for x in u}
    stream=hashlib.sha256()
    records=[]
    sizes=[]
    slabs=[]
    started=time.monotonic()
    maxdiff=0.
    for j in range(1,STEPS+1):
        batch=course.contacts(i,j)
        blocks,marker=targets(batch,lex)
        text=stimuli(batch)
        assert not any(s in deny for u in text for s in u)
        stream.update(marker.encode())
        effect=currents(author,text)
        assert all(torch.isfinite(v).all()for v in effect)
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
        records.append((marker,*blocks,*effect))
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
            print("OPENHOUSE",i,"intake",j,maxdiff,round(time.monotonic()-started,1),flush=True)
    assert stream.hexdigest()==cfg["course"]
    assert identity(model)==cfg["parent"]
    check(d,t0)
    proof=dict(cfg=cfg,files=slabs,sizes=sizes,maxdiff=maxdiff,engine=str(torch.__version__))
    save(d/"cache.json",dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t0))
    assert verify(d/"cache.json")==proof


def batches(d,cfg):
    data=verify(d/"cache.json")
    assert data["cfg"]==cfg and len(data["files"])==STEPS//BLOCK
    course_hash=hashlib.sha256()
    pos=0
    for m,ref in enumerate(data["files"],1):
        src=seal(d,m)
        assert src.stat().st_size<10*2**20 and sha(src)==ref
        table=torch.load(src,map_location="cpu",weights_only=True)
        assert table["cfg"]==cfg and table["j"]==m*BLOCK and len(table["arrays"])==BLOCK
        for row in table["arrays"]:
            pos+=1
            assert [row[1].numel(),int((row[2]>=0).sum())]==data["sizes"][pos-1]
            course_hash.update(row[0].encode())
            if pos==STEPS:assert course_hash.hexdigest()==cfg["course"]
            yield row


if __name__=="__main__":
    setup()
    intake(Path(sys.argv[1]),int(sys.argv[2]))
