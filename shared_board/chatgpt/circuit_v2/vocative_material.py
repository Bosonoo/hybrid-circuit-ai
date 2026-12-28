"""Precompute diagnostic teaching features from the single frozen author. No answer replay."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vocative_cell as cell
from vocative_cell import (folder,guard,src,read,save,torch,sha,setup,pin,ARMS,extract,observed,old,
                           fresh,basis,identity,fingerprint)
from helmsman_fit import PRAC
SIZE=8


def code():return dict(sensor=pin(cell.code()),material=sha(Path(__file__)))


def origin(h,i):
    d=folder(h,i)
    cfg=read(d/"check.json")["cfg"]
    assert cfg["seed"]==i and cfg["code"]==cell.code()and cfg["package"]==src.proof(h,i)["sha"]
    assert cfg["project"]==fingerprint(basis())and cfg["origin"]==fingerprint(fresh(i).state_dict())
    assert pin([old.extra(i,k)for k in range(128)])==PRAC[i-1]
    return dict(check=cfg,code=code(),training=PRAC[i-1],engine=str(torch.__version__))


def course(idx):
    assert 0<=idx<128//SIZE
    return range(idx*SIZE,(idx+1)*SIZE)


def pack(i,idx):
    return [v for k in course(idx)for v in old.group(i,k)[0]]


def validated(d,cfg,idx):
    path=d/f"part{idx}.pt"
    r=read(d/f"part{idx}.json")
    assert r["parent"]==pin(cfg)and r["i"]==idx
    assert path==path.resolve()and sha(path)==r["file"]and path.stat().st_size==r["size"]<=2**27
    blocks=torch.load(path,map_location="cpu",weights_only=True)
    assert fingerprint(blocks)==r["signals"]and len(blocks)==2*SIZE
    data=pack(cfg["check"]["seed"],idx)
    assert pin(data)==r["language"]
    for block,task in zip(blocks,data,strict=True):
        assert block[0].size(-1)==40 and block[1].size(0)==len(ARMS)
        assert block[2].sum(1).tolist()==[len(cell.decks.WORD.findall(m))for m,y in task]
    return blocks,r


@torch.no_grad()
def cache(h,i):
    d=folder(h,i)
    cfg=origin(h,i)
    actor,ref=src.load(h,i,"joint")
    assert identity(actor)==cfg["check"]["author"]and ref["sha"]==cfg["check"]["package"]
    p=basis()
    receipts=[]
    for idx in range(128//SIZE):
        if idx%4==0:t=time.monotonic()
        guard(d,t)
        path=d/f"part{idx}.pt"
        receipt=d/f"part{idx}.json"
        assert path.resolve()==path and receipt.resolve()==receipt
        if not receipt.exists():
            samples=[]
            start=time.monotonic()
            lesson=pack(i,idx)
            tokens=work=0
            for v in lesson:
                signals,n,w=extract(actor.author,p,[text for text,_ in v])
                tokens+=n;work+=w
                samples.append(signals)
            if not idx:assert fingerprint(samples[0])==cfg["check"]["sig"]
            size=sum(x.numel()*x.element_size()for batch in samples for x in batch)
            guard(d,t,size+2**20)
            mark=fingerprint(samples)
            if not path.exists():save(path,samples)
            assert fingerprint(torch.load(path,map_location="cpu",weights_only=True))==mark
            save(receipt,dict(i=idx,parent=pin(cfg),file=sha(path),size=path.stat().st_size,
                  n=tokens,padded=work,signals=mark,language=pin(lesson),seconds=time.monotonic()-start))
            del samples
        blocks,row=validated(d,cfg,idx)
        del blocks
        receipts.append(row)
        print("VOCATIVE cache",i,idx,row["n"],round(row["seconds"],1),flush=True)
        guard(d,t)
    assert identity(actor)==cfg["check"]["author"]
    p=d/"teaching.json"
    record=dict(cfg=cfg,parts=receipts)
    if not p.exists():save(p,record)
    assert read(p)==record


def readout(h,i):
    d=folder(h,i)
    cfg=origin(h,i)
    y=read(d/"teaching.json")
    assert y["cfg"]==cfg
    receipts=[];material=[]
    for idx in range(128//SIZE):
        blocks,r=validated(d,cfg,idx)
        receipts.append(r)
        for block,q in zip(blocks,pack(i,idx),strict=True):
            material.append((block,torch.tensor([label for _,label in q])))
    assert len(material)==256 and receipts==y["parts"]
    return material,y


if __name__=="__main__":
    setup()
    for k in sys.argv[2:]:cache(Path(sys.argv[1]),int(k))
