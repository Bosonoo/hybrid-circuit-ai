"""FRESNEL. One unmodified observation per decision. Synthetic, direct-language audit only."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lectern_fit as f
import fresnel_cases as deck
import vocative_run as v
from vocative_run import torch,sha,pin,save,read,setup,fingerprint,identity,src,observed,basis,extract
from fresnel_cases import KEYS,task
LOCK="5c8e6a1e0d694285017a8ae114a382dad059b07309a7349742b39f40bf8da5f6"
ARMS=("sweepcov","middle","middleproduct","middlecov","middleboth","middlelive","middlereverse")


def folder(h,i):
    d=h/"v2fresnel29"/str(i)
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def budget(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<255*2**20


def project(h,i):
    assert pin(deck.manifest())==LOCK
    base=v.folder(h,i)
    receipt=read(base/"teaching.json")
    assert receipt["cfg"]==f.source.origin(h,i)
    parent=receipt["cfg"]["check"]
    models={}
    checkpoints={}
    for a in (*ARMS,"middlefree"):
        source=f.earlier if a in f.earlier.ALL else f
        pairs,r=source.load(h,i,a,receipt)
        assert r["replay"]==10 and r["cfg"]["steps"]==4096
        if a=="middlefree":
            assert checkpoint["rows"]==r["rows"]
            assert fingerprint(pairs[4096].state_dict())==fingerprint(models["middlecov"].state_dict())
            continue
        if a=="middlecov":checkpoint=r
        models[a]=pairs[4096]
        assert sum(p.numel()for p in models[a].parameters())==7047
        checkpoints[a]=dict(mark=r["mark"]["file"],model=fingerprint(models[a].state_dict()),
                            training=pin(r["cfg"]),words=sum(x["words"]for x in r["rows"]))
    assert len({q["words"]for q in checkpoints.values()})==1
    meta=dict(seed=i,code=sha(Path(__file__)),cases=sha(Path(deck.__file__)),check=pin(f.code()),
              instrument=pin(v.code()),engine=str(torch.__version__),deck=LOCK,models=checkpoints,
              actor=parent["author"],package=parent["package"],basis=parent["project"])
    return models,meta


@torch.no_grad()
def sample(author,project0,models,key,rev):
    q=task(*key)
    outputs={}
    samples={}
    n=padded=0
    for j in v.order(range(4),rev):
        xs,real,count=extract(author,project0,[row[j]for row in q])
        samples[j]=fingerprint(xs)
        n+=real
        padded+=count
        outputs[j]={a:v.decision.choice(models[a],observed(xs,f.earlier.tap(a)
            if a in f.earlier.ALL else f.tap(a)))for a in v.order(ARMS,rev)}
    return dict(messages=pin(q),words=sum(len(deck.words(m))for row in q for m in row),
                signals=[samples[j]for j in range(4)],pieces=n,padded=padded,
                y={a:[outputs[j][a]for j in range(4)]for a in ARMS})


def receipt(d,cfg,index,phase):
    assert phase in ("exam","repeat")
    path=d/f"{phase}_{index}.json"
    assert path==path.resolve()
    r=read(path)
    assert r["cfg"]==pin(cfg)and r["index"]==index and r["stamp"]==pin(r["data"])
    z=r["data"]
    assert z["messages"]==deck.manifest()[index]and set(z["y"])==set(ARMS)
    assert all(len(g)==4 and all(len(col)==24 for col in g)for g in z["y"].values())
    return r


def inspect(h,i):
    d=folder(h,i)
    models,cfg=project(h,i)
    x,y=[read(d/(phase+".json"))for phase in ("exam","repeat")]
    assert x["cfg"]==y["cfg"]==cfg
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])
    assert len(x["proof"])==len(KEYS)
    parts=[]
    for j,k in enumerate(x["proof"]):
        a,b=[receipt(d,cfg,j,phase)for phase in ("exam","repeat")]
        assert a["data"]==b["data"]and a["stamp"]==k
        parts.append(a["data"])
    return x,y,parts


@torch.no_grad()
def run(h,i,phase):
    t=time.monotonic()
    d=folder(h,i)
    budget(d,t)
    assert phase in ("exam","repeat")
    models,cfg=project(h,i)
    actor,ref=src.load(h,i,"joint")
    project0=basis()
    assert identity(actor)==cfg["actor"]and ref["sha"]==cfg["package"]
    assert fingerprint(project0)==cfg["basis"]
    rev=phase=="repeat"
    proof={}
    total=0
    for j in v.order(range(len(KEYS)),rev):
        budget(d,t)
        path=d/f"{phase}_{j}.json"
        assert path==path.resolve()
        if not path.exists():
            s=time.monotonic()
            data=sample(actor.author,project0,models,KEYS[j],rev)
            if rev:assert data==receipt(d,cfg,j,"exam")["data"]
            save(path,dict(cfg=pin(cfg),index=j,stamp=pin(data),data=data,ms=round(1000*(time.monotonic()-s))))
        part=receipt(d,cfg,j,phase)
        if rev:assert part["data"]==receipt(d,cfg,j,"exam")["data"]
        total+=part["ms"]
        proof[j]=part["stamp"]
        if len(proof)%4==0 or len(proof)==1:
            print("FRESNEL",i,phase,len(proof),KEYS[j][0],round(time.monotonic()-t,1),flush=True)
        budget(d,t)
        assert total<3600000
    assert identity(actor)==cfg["actor"]
    for a,m in models.items():assert cfg["models"][a]["model"]==fingerprint(m.state_dict())
    data=[proof[j]for j in range(len(KEYS))]
    report=dict(cfg=cfg,proof=data,stamp=pin(data),ms=total)
    final=d/(phase+".json")
    if not final.exists():save(final,report)
    assert read(final)==report
    if rev:inspect(h,i)


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:run(Path(sys.argv[1]),int(k),sys.argv[2])
