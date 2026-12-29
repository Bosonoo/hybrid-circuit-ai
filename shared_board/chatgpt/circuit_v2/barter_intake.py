"""BARTER. Cache inputs from the frozen sensory surface, independently of teaching."""
from pathlib import Path
import hashlib, sys, time, shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_cases as study
import barter_exam as fresh
import openhouse_intake as base
import pairwork_train as start
from openhouse_intake import (torch,setup,Lexicon,floor,identity,pin,sha,save,verify,hear,t,
                              fingerprint,BLOCK,STEPS)
from barter_cases import SIZE
from worksheet_intake import batches as original

ROOT="v2barter30"
STAMP="a380fb2ad0fa0283c8716122d3f8d32f83d9669d8dca024c22ac6888a1f04af2"
PINS=("efd42ccc57421a6045a2b2a12cdb0371931280d333c5854ac2db00f3bdfb6177",
      "2062b69b5d15ae34e41efc602fa88c57d977e8d81ba22d61d0db2d9a2279bd4d",
      "693724250a2bcc1c559deb3ed08032f9ecdd336fd428ef3609a7e5c28dacfdbd")


def folder(h,i):
    assert h.is_dir() and h.resolve()==h and i in (1,2,3)
    root=h/ROOT/str(i)
    assert root.resolve()==root and not any((d/".git").exists()for d in (root,*root.parents))
    root.mkdir(parents=True,exist_ok=True)
    return root


def check(d,t0,reserve=0):
    assert time.monotonic()-t0<3600 and shutil.disk_usage(d).free>17*2**30+reserve+16*2**20
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())+reserve<360*2**20


def settings(h,i,src):
    p,meta=start.source(h,i,"again")
    assert src["original"]==meta["parent"] and fresh.audit()==STAMP
    return dict(seed=i,parent=src["model"],pack=src["fit"],training=src["training"],fixed=meta["parent"],
                rehearsal=sha(p/"cache.json"),course=PINS[i-1],exam=STAMP,
                scripts=[sha(Path(k))for k in (__file__,study.__file__,fresh.__file__,base.__file__)],
                interface=start.code())


def currents(author,lines,bank,old):
    e=author.surface.lines(lines)
    net=author.net
    bank,(sig,mode),_,old,prime,_,_,extra=author.signals(net,net.threader,bank,e,old)
    current=author.drive(sig,e,extra)
    share=hear.cell.share(author.sample[0])
    assert torch.equal(share,author.sample[-1])
    return (sig,mode,prime,current,share),bank,old


def stack(data):return tuple(torch.stack(z,1)for z in zip(*data,strict=True))


def expand(t,n):return t[:,None].expand(-1,n,*t.shape[1:]).reshape(len(t)*n,*t.shape[1:])


def prompts(events):
    return [[q[0]for q in r["history"]]for r in events]


@torch.no_grad()
def sensory(author,text):
    # Every row has one heard account, followed either by independent contacts
    # or by an ordinary sequence. Only the request strings reach this function.
    assert len(text)==SIZE and all(len(q)==9 for q in text)
    bank=author.net.floor.initial(SIZE)
    old=floor.empty(bank)
    first,b,o=currents(author,[v[0]for v in text],bank,old)
    branches=[v for s in text for v in s[1:]]
    later,_,_=currents(author,branches,expand(b,8),expand(o,8))
    serial=[]
    for col in range(1,9):
        val,b,o=currents(author,[s[col]for s in text],b,o)
        serial.append(val)
    return stack([first]),stack([later]),stack(serial)


def tokens(lex,groups,side):
    assert side in ("root","branch","serial")
    rows=[lex.package(s)for s in groups]
    if side=="branch":rows=[[x[1:]for x in rec]for rec in rows]
    span=(max(len(z[0])for z in rows)+15)//16*16
    assert span<=288 and span>0
    def line(x,fill):
        more=[fill]*(span-len(x))
        return more+x if side=="root"else x+more
    x,y,g,l=tuple(torch.tensor([line(z[k],fill)for z in rows])for k,fill in enumerate((0,-100,-100,0)))
    assert torch.equal(x[:,1:][y[:,:-1]>=0],y[y>=0])and torch.equal(y!=-100,g!=-100)
    if side=="root":
        assert x[:,-1].eq(3).all()and x[:,-2].eq(2).all()and y[:,-2].eq(3).all()
    elif side=="branch":
        assert x[:,0].eq(1).all() and l.eq(0).all()
    return x,y,g,l


def encode(events,lex,arm):
    batch=study.targets(events,arm)
    root=tokens(lex,[(v[0],)for v in batch],"root")
    branch=tokens(lex,[(turn,)for v in batch for turn in v[1:]],"branch")
    serial=tokens(lex,batch,"serial")if arm=="serial"else None
    return root,branch,serial


def comparison(x):
    y=x[1]
    return (int(x[0].ne(0).sum()),sorted(y[y>=0].tolist()),sorted(x[2][y>=0].tolist()))


def checks(events,lex):
    a,b,s=encode(events,lex,"serial")
    x,y,_=encode(events,lex,"swap")
    assert all(torch.equal(e,f)for e,f in zip(a,x,strict=True))
    one,two,full=[comparison(z)for z in (a,b,s)]
    assert two==comparison(y)
    assert one[0]+two[0]==full[0] and sorted(one[1]+two[1])==full[1] and sorted(one[2]+two[2])==full[2]
    # Both intervention and original branches have the very same owner text.
    assert b[0].shape==y[0].shape
    keep=b[0].eq(2).long().cumsum(1).eq(0)|b[0].eq(2)
    assert torch.equal(b[0][keep],y[0][keep])
    assert torch.equal(b[0].eq(2),y[0].eq(2))
    return [s[0].numel(),a[0].numel()+b[0].numel(),full[0],len(full[1]),pin(full)]


def rehearse(v,j):
    which=[j%2,4+j%2,6,7]
    return tuple(t[which]for t in v[1:-1])


def pack(row,old,j,lex,arm,i):
    events=study.lesson(i,j)
    assert pin(events)==row[0]
    a,b,s=encode(events,lex,arm)
    first,later,sequential=row[1:]
    if arm=="serial":
        serial=tuple(torch.cat((v,t),1)for v,t in zip(first,sequential,strict=True))
        data=(s+serial,)
    else:
        data=(a+first,b+later)
    idx=torch.tensor([8*w["donor"]+j for w in events for j in (6,7)])
    dirs=torch.tensor([w["direction"]for w in events])
    ref=rehearse(old,j)
    mk=pin([row[0],old[0],j])
    return mk,ref,data,idx,dirs


def batches(h,i,cfg,arm):
    assert arm in study.ARMS
    d=folder(h,i)
    cached=verify(d/"cache.json")
    assert cached["cfg"]==cfg and cached["engine"]==start.device.CPU
    assert len(cached["files"])==STEPS//BLOCK and len(cached["sizes"])==STEPS
    lex=Lexicon(h,i)
    basepath,basecfg=start.source(h,i,"again")
    assert sha(basepath/"cache.json")==cfg["rehearsal"]
    old=iter(original(basepath,basecfg))
    stream=hashlib.sha256()
    j=0
    for m,ref in enumerate(cached["files"],1):
        path=base.seal(d,m)
        assert sha(path)==ref and path.stat().st_size<19*2**20
        part=torch.load(path,map_location="cpu",weights_only=True)
        assert part["cfg"]==cfg and part["j"]==m*BLOCK and len(part["arrays"])==BLOCK
        for row in part["arrays"]:
            j+=1
            stream.update(row[0].encode())
            if j==STEPS:assert stream.hexdigest()==cfg["course"]
            yield pack(row,next(old),j,lex,arm,i)


@torch.no_grad()
def intake(h,i):
    t0=time.monotonic()
    d=folder(h,i)
    check(d,t0)
    actor,src=start.continuing(h,i)
    cfg=settings(h,i,src)
    lex=Lexicon(h,i)
    author=actor.author
    assert author.lex.legal==lex.legal
    if (d/"cache.json").exists():
        assert sum(1 for _ in batches(h,i,cfg,"fork"))==STEPS
        return
    held={v for q in fresh.all_cases()for v in q["questions"]}
    for v in held:author.surface.parse(v)
    for r in fresh.all_cases():
        for a,b in zip(r["questions"],r["answers"],strict=True):
            lex.package([study.w.put(a,b,"exam")])
    stream=hashlib.sha256()
    slabs=[];records=[];sizes=[]
    gap=0.
    for j in range(1,STEPS+1):
        events=study.lesson(i,j)
        sizes.append(checks(events,lex))
        marker=pin(events)
        stream.update(marker.encode())
        text=prompts(events)
        assert not any(z[0]in held for z in text)
        first,later,seq=sensory(author,text)
        assert all(torch.isfinite(v).all()for v in (*first,*later,*seq))
        if j in (1,2,3,100,320,640):
            # Sibling targets never feed into a branch. Change one future
            # owner query. The current account and other branches must hold.
            alt=[[w if k!=5 else text[(r+1)%SIZE][5]for k,w in enumerate(s)]for r,s in enumerate(text)]
            other,after,_=sensory(author,alt)
            assert all(torch.equal(u,v)for u,v in zip(first,other,strict=True))
            for u,v in zip(later,after,strict=True):
                ix=torch.arange(SIZE*8)%8!=4
                gap=max(gap,float((u[ix]-v[ix]).abs().max()))
            for k in range(1,9):
                truth=base.currents(author,[[r[0],r[k]]+["Blank."]*(base.SLOTS-2)for r in text])
                for a,b,c in zip(first,later,truth,strict=True):
                    assert torch.equal(a[:,0],c[:,0])
                    gap=max(gap,float((b[k-1::8,0]-c[:,1]).abs().max()))
            assert gap<.01,gap
        records.append((marker,first,later,seq))
        if j%BLOCK==0:
            check(d,t0,19*2**20)
            p=base.seal(d,j//BLOCK)
            row=dict(cfg=cfg,j=j,arrays=records)
            if not p.exists():
                with p.open("xb")as f:torch.save(row,f)
            assert p.stat().st_size<19*2**20
            val=torch.load(p,weights_only=True,map_location="cpu")
            assert val["cfg"]==cfg and val["j"]==j and len(val["arrays"])==BLOCK
            for cur,prev in zip(records,val["arrays"],strict=True):
                assert cur[0]==prev[0] and fingerprint(cur[1:])==fingerprint(prev[1:])
            slabs.append(sha(p))
            records=[]
            print("BARTER",i,"intake",j,round(time.monotonic()-t0,1),p.stat().st_size,gap,flush=True)
    assert stream.hexdigest()==cfg["course"] and identity(actor)==cfg["parent"]
    check(d,t0)
    proof=dict(cfg=cfg,files=slabs,sizes=sizes,maxdiff=gap,engine=str(torch.__version__))
    save(d/"cache.json",dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t0))
    assert verify(d/"cache.json")==proof


if __name__=="__main__":
    setup()
    intake(Path(sys.argv[1]),int(sys.argv[2]))
