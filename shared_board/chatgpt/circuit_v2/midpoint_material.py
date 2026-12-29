"""MIDPOINT. Freeze language inputs on the native CPU reader before using GPU training."""
from pathlib import Path
from functools import lru_cache
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midpoint_cases as course
import pilothouse_pack as source
import fourfold_fit as earlier
import contralto_material as observe
from pilothouse_pack import torch,save,read,sha,pin,setup,identity,fingerprint
from vocative_cell import align,pad,basis
from midpoint_cases import teaching,panel_lines,PANELS,ARMS

ROOT = "v2midpoint29"
LIMIT = 768*2**20
PROOFS = (
    "ddb682638b3f483255d0b84794ee27891b25596ee2440c9e5fc9d6752b533c75",
    "72ec23810002b58cd46e5bb6ed051d66d4348d781738b6b48b39abcf10875439",
    "711500d9873ba6a213270eab8791d135187e856af6fc797c4bc58e94d5e51709"
)
PREFIX = ("embedding.weight",*(f"layers.{k}." for k in range(6)))


def folder(h,i):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    d = h/ROOT/str(i)
    assert d.resolve()==d and all(not (p/".git").exists() for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t,extra=0):
    assert time.monotonic()-t < 3600 and shutil.disk_usage(d).free > 17*2**30+extra
    assert sum(p.stat().st_size for p in d.rglob("*") if p.is_file())+extra < LIMIT


def code():
    return dict(material=sha(Path(__file__)),course=sha(Path(course.__file__)),
                parent=pin(earlier.code()),source=sha(Path(source.__file__)),
                panels=[sha(Path(m.__file__)) for m in course.SOURCES.values()])


def lines(i,part):
    if part=="lessons":
        return [s for batch in teaching(i) for s,_ in batch]
    assert part=="questions"
    return [s for name in PANELS for s in panel_lines(name)]


def schedule(i):
    return [j+128*((r//128)%4) for r,j in enumerate(earlier.stream(i)*4)]


def bundle(d,name):
    p = d/(name+".pt")
    assert name in ("provider","lessons","questions") and p.resolve()==p
    return p


def put(d,name,q):
    p = bundle(d,name)
    if not p.exists(): save(p,q)
    f = sha(p)
    back = torch.load(p,map_location="cpu",weights_only=True)
    assert fingerprint(q)==fingerprint(back)
    return dict(file=f,bytes=p.stat().st_size,hash=fingerprint(q))


def obtain(d,name,rec):
    p = bundle(d,name)
    check = rec[name]
    assert p.stat().st_size==check["bytes"] and sha(p)==check["file"]
    q = torch.load(p,map_location="cpu",weights_only=True)
    assert fingerprint(q)==check["hash"]
    return q


def ready(h,i):
    d = folder(h,i)
    r = read(d/"ready.json")
    assert r["proof"]==pin(r["data"])
    cfg = r["data"]
    assert cfg["seed"]==i and cfg["source"]==code()
    assert PROOFS[i-1]==cfg["course"]==pin(course.audit(i))
    assert cfg["order"]==pin(schedule(i))
    return cfg


def pack(author,strings):
    unique = list(dict.fromkeys(strings))
    slots = {s:j for j,s in enumerate(unique)}
    index = torch.tensor([slots[s] for s in strings], dtype=torch.long)
    token,word = zip(*(align(author.lex,s) for s in unique),strict=True)
    ids = pad(token,max(map(len,token)))
    site = pad(word,max(map(len,word)))
    body = torch.empty(len(unique),site.shape[1],39)
    for a in range(0,len(unique),64):
        raw,_,seen = author.surface.lines(unique[a:a+64],width=site.shape[1])
        assert torch.equal(seen,site[a:a+64]>0) and torch.isfinite(raw).all()
        body[a:a+64].copy_(raw)
    lengths = torch.tensor(list(map(len,token)))
    assert (ids[:,0]==0).all() and (ids[:,1]==1).all()
    assert (ids[torch.arange(len(ids)),lengths-1]==3).all()
    assert (site.max(dim=1).values<lengths-1).all()
    assert (site>0).sum(1).tolist()==list(map(lambda s:len(course.words(s)),unique))
    return dict(text=pin(strings),index=index,ids=ids,site=site,body=body,lengths=lengths)


@torch.no_grad()
def create(h,i):
    d = folder(h,i)
    start = time.monotonic()
    guard(d,start,288*2**20)
    record = course.audit(i)
    assert pin(record)==PROOFS[i-1]
    actor, ref = source.load(h,i,"joint")
    author = actor.author
    parent = identity(actor)
    assert ref["cfg"]["engine"]==str(torch.__version__) and source.TOTAL==52775357
    head = earlier.cell.create(i,"middlecov")
    start_mark = fingerprint(head.state_dict())
    p = basis()
    base = author.net.writer.base
    assert len(base.layers)==12 and base.embedding.weight.shape==(4096,640)
    prefix = {k:x.detach().clone() for k,x in base.state_dict().items() if k.startswith(PREFIX)}
    assert len(prefix)==37 and sum(x.numel() for x in prefix.values())==4096*640+6*4097280
    prov = dict(seed=i,source=code(),course=pin(record),package=ref["sha"],actor=parent,
                count=source.TOTAL,head=start_mark,weights=fingerprint(prefix),basis=fingerprint(p),
                engine=str(torch.__version__),order=pin(schedule(i)))
    raw = lines(i,"lessons")
    (x,v),_,_ = observe.extract(author,p,raw[:32])
    observe.verify(author,p,raw[:32],(x,v),
                   sum(len(align(author.lex,s)[0]) for s in raw[:32]),
                   32*max(len(align(author.lex,s)[0]) for s in raw[:32]))
    point = head((x,None,v))[0].detach()
    payload = dict(prefix=prefix,projection=p,head=head.state_dict(),features=x,mask=v,scores=point)
    prov["provider"] = put(d,"provider",payload)
    del payload,prefix
    for part in ("lessons","questions"):
        guard(d,start,96*2**20)
        batch = pack(author,lines(i,part))
        check = put(d,part,batch)
        pos = batch["index"] if part=="questions" else batch["index"].reshape(512,32)[schedule(i)].flatten()
        values = (batch["site"]>0).sum(1)[pos]
        if part=="lessons":
            words = values.view(-1,32).sum(1).tolist()
            assert sum(words)==record["train"]["words"]*8
            # When the original CPU fit exists its update order must also agree.
            path = h/"v2fourfold29"/str(i)/"equal"/"fit.json"
            assert path.resolve()==path
            if path.exists():
                r = read(path)
                earlier.check_exposure(i,r)
                assert r["cfg"]["start"]==start_mark and r["cfg"]["seed"]==i
                assert [u["words"] for u in r["rows"]]==words
                prov["earlier"] = sha(path)
            prov["word_counts"] = pin(words)
        prov[part] = dict(**check,phrases=len(pos),unique=len(batch["ids"]),tokens=int(batch["lengths"][pos].sum()),
                    words=int(values.sum()),pad=batch["ids"].shape[1],text=batch["text"])
        print("MIDPOINT",part,i,len(batch["ids"]),len(pos),int(values.sum()),int(batch["lengths"][pos].sum()),
              batch["ids"].shape[1],round(time.monotonic()-start,1),flush=True)
        del batch
    assert identity(actor)==parent
    doc = d/"ready.json"
    guard(d,start)
    if not doc.exists():save(doc,dict(data=prov,proof=pin(prov),seconds=time.monotonic()-start))
    assert ready(h,i)==prov
    print("MIDPOINT sealed",i,pin(prov),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    setup()
    for k in sys.argv[2:]: create(Path(sys.argv[1]),int(k))
