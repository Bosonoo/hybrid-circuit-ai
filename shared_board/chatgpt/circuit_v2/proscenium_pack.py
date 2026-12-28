"""PROSCENIUM. Rebuild the final full author on CPU and retain the identical hand and linkage."""
from pathlib import Path
import sys,time,shutil,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_pack as link
import repertory_final as study
import proscenium_cases as cases
from pilothouse_pack import (sim,verified,unpack,c,setup,read,save,sha,pin,fingerprint,
                            TOTAL,EXTRA,torch,rows,identity)
from bandstand_pack import contents,train,reader,RULE,identical
from proscenium_cases import ARMS,COURSES
from repertory_final import fit,compact
ROOT="v2proscenium29"
DECK="7462ac3ca547f094f6d3a1fb872b6341b8b634a4beb23b4bdaafae8b5b06e49d"


def folder(h,i):
    assert i in (1,2,3)and h.resolve()==h and h.is_dir()
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(h,i,t,reserve=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+reserve
    assert sum(p.stat().st_size for p in folder(h,i).rglob("*")if p.is_file())+reserve<3*2**30


def code():
    return dict(start=pin(link.code()),end=pin(study.code()),deck=sha(Path(cases.__file__)),
                pack=sha(Path(__file__)))


def receipt(h,i,b):
    d=compact.place(h,i,"full",b)
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
    row,=[r for r in rows("runs","repertory")if r["seed"]==i and r["cycle"]==b and r["arm"]=="full"]
    assert row["exam"]==x["stamp"]and row["repeat"]==sha(d/"repeat.json")
    assert z["code"]==compact.code()and row["model"]==z["model"]["model"]
    ck=fit.snapshot(h,i,"full",b)
    assert row["adjust"]==ck["cfg"]["adjust"]==49805009 and row["replay"]==10
    assert ck["mark"]["file"]==row["checkpoint"]and ck["mark"]["model"]==row["trained"]
    if b==4:
        path=study.place(h,i,"full")
        p,q=(read(path/(s+".json"))for s in ("exam","repeat"))
        r,=[v for v in rows("runs","repertoryfinal")if v["seed"]==i and v["arm"]=="full"]
        u=p["proof"]
        assert u==q["proof"]and pin(u)==p["stamp"]==q["stamp"]==r["exam"]
        assert sha(path/"repeat.json")==r["repeat"]and u["code"]==study.code()
        study.compare(h,i,"full",u["trials"],u["model"])
        assert u["model"]==z["model"]
    return ck,row


@torch.no_grad()
def rebuild(h,out,i,b):
    assert b in (2,4)
    start=fit.snapshot(h,i,"full",1)
    ck,r=receipt(h,i,b)
    net,part,_,lex,s,cfg=fit.full.prepare(h,out,i,"twelve","cpu",False)
    assert cfg==start["cfg"]
    history=fit.restore(fit.place(h,i,"full",b),part,ck["cfg"],fit.STEPS)
    assert history==ck["tape"]
    fit.verify_model(net,part,ck["cfg"])
    adjusted={k for k,v in net.named_parameters()if id(v)in set(map(id,part.parameters()))}
    assert sum(x.numel()for k,x in net.named_parameters()if k in adjusted)==49805009
    net.writer.goal.method="both"
    assert net.inlet.workorder=="need"and fingerprint(net.switchplate.state_dict())==cfg["reader"]
    vote,info=train.load(h,i,"guide","cpu")
    assert info["cfg"]["source"]["threader"]==fingerprint(net.threader.state_dict())
    net["threader"]=train.Receiver(net.threader,vote)
    gate,rep=reader.learn.load(h,i,RULE,"cpu")
    assert rep["mark"]["file"]==next(v for v in rows("runs","sparekeyr")
                            if v["seed"]==i and v["arm"]==RULE)["file"]
    net["switchplate"]=gate
    assert fingerprint(net.state_dict())==r["model"]
    assert not any(x.requires_grad for x in net.parameters())
    return net,lex,s,adjusted,r


def parent(h,i):
    earlier=link.proof(h,i)
    base=verified(link.folder(h,i)/"desk.pt",earlier["sha"],256*2**20)
    assert base["cfg"]==earlier["cfg"]and fingerprint(base["extra"])==base["cfg"]["added"]
    assert c.count(base["extra"])==EXTRA
    return base,earlier


def proof(h,i):
    d=folder(h,i)
    r=read(d/"sealed.json")
    cfg=r["cfg"]
    assert cfg["seed"]==i and cfg["code"]==code()and cfg["n"]==TOTAL and cfg["steps"]==2560
    assert cfg["deck"]==DECK==cases.audit(i)and (d/"desk.pt").stat().st_size==r["size"]
    assert link.proof(h,i)["sha"]==cfg["parent"]and cfg["engine"]==str(torch.__version__)
    return r


def load(h,i,course,arm):
    assert course in COURSES and arm in ARMS
    if course=="opening":return link.load(h,i,arm)
    rec=proof(h,i)
    cfg=rec["cfg"]
    doc=verified(folder(h,i)/"desk.pt",rec["sha"],256*2**20)
    assert set(doc)=={"cfg","earlier","extra"}and doc["cfg"]==cfg
    assert fingerprint(doc["extra"])==cfg["added"]
    actor=unpack(doc["earlier"])
    assert fingerprint(actor.author.net.state_dict())==cfg["writer"]
    actor=c.connect(actor,doc["extra"],arm)
    assert fingerprint(actor.author.net.floor.state_dict())==cfg["initial"if arm=="parent"else"adjusted"]
    assert fingerprint(actor.author.net.switchplate.state_dict())==cfg["switch"]
    return actor,rec


@torch.no_grad()
def create(h,out,i,b=4):
    start=time.monotonic()
    verify_only=b==2
    d=folder(h,i)
    guard(h,i,start,256*2**20)
    assert cases.audit(i)==DECK
    net,lex,s,tunable,r=rebuild(h,out,i,b)
    base,earlier=parent(h,i)
    old=base["earlier"]
    src=earlier["cfg"]
    _,ref=receipt(h,i,1)
    assert src["writer"]==ref["model"]and ref["course"]==r["course"]
    assert ref["reader"]==r["reader"]==src["switch"]
    now=contents(h,i,net,lex,s)
    then=old["writer"]
    assert now.keys()==then.keys()
    for k in ("format","alphabet","legal","seed"):assert now[k]==then[k]
    identical(now["surface"],then["surface"])
    assert fingerprint(now["fixed"])==fingerprint(then["fixed"])
    a,z=now["parameters"],then["parameters"]
    assert a.keys()==z.keys()
    diff={k for k in a if not torch.equal(a[k],z[k])}
    assert diff and diff<=tunable,(sorted(diff-tunable)[:12])
    assert fingerprint(net.floor.state_dict())==src["initial"]
    assert fingerprint(net.switchplate.state_dict())==src["switch"]
    count=sum(a[k].numel()for k in diff)
    print("PROSCENIUM",i,b,"changed tensors",len(diff),"scalars in changed tensors",count,flush=True)
    cfg=dict(code=code(),seed=i,deck=DECK,steps=640*b,engine=str(torch.__version__),
          parent=earlier["sha"],prior=src["writer"],writer=r["model"],added=src["added"],switch=src["switch"],
          adjusted=src["adjusted"],initial=src["initial"],n=TOTAL,extra=EXTRA,
          changes=pin(sorted(diff)),count=count,course=r["course"],exam=r["exam"],snapshot=r["checkpoint"])
    hdr=dict(old["identity"],model=r["model"],source=pin(r),exam=r["exam"],snapshot=r["checkpoint"])
    screen=dict(old,writer=now,identity=hdr)
    actor=unpack(screen)
    identical(net.state_dict(),actor.author.net.state_dict())
    identical(dict(net.named_buffers()),dict(actor.author.net.named_buffers()))
    assert fingerprint(c.connect(actor,base["extra"],"joint").author.net.floor.state_dict())==cfg["adjusted"]
    if verify_only:
        print("PROSCENIUM compatibility only, no speech or checkpoint",flush=True)
        return
    path=d/"desk.pt";seal=d/"sealed.json"
    assert path==path.resolve()and seal==seal.resolve()
    if not path.exists():
        assert not seal.exists()
        with path.open("xb")as f:torch.save(dict(cfg=cfg,earlier=screen,extra=base["extra"]),f)
    mark=dict(cfg=cfg,sha=sha(path),size=path.stat().st_size)
    if not seal.exists():save(seal,mark)
    assert proof(h,i)==mark
    del base,old,net,screen,actor,now,then,a,z
    gc.collect()
    for arm in ARMS:
        actor,_=load(h,i,"returning",arm)
        assert actor.author.variant==arm
        del actor
    guard(h,i,start)
    print("PROSCENIUM package",i,mark["sha"],mark["size"],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    setup()
    assert sys.argv[3]in ("pack","test")
    for k in sys.argv[4:]:create(Path(sys.argv[1]),Path(sys.argv[2]),int(k),2 if sys.argv[3]=="test"else 4)
