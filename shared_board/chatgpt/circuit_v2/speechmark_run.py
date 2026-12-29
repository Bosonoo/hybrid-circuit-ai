"""SPEECHMARK. Same frozen writer, all command heads, no training or desktop output."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import speechmark_cases as deck
import chorus_run as earlier
from chorus_run import (train,fixed,identity,setup,pin,sha,torch,read,save,
                        fingerprint,extract,choice,ARMS)
ROOT="v2speechmark29"
BATCH=28
STAMP="8b18f82f6ae869d39f9bf4f7e51bde8a38ade91db393a096674d48870ed5df99"


def folder(h,i):
    d=h/ROOT/str(i)
    assert h.is_absolute()and i in (1,2,3)and d.resolve()==d and not any((p/".git").exists()for p in d.parents)
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(d).free>17*2**30+2**24
    assert sum(v.stat().st_size for v in d.iterdir() if v.is_file())<240*2**20


def reference(h,i):
    d=earlier.folder(h,i)
    a,b=[read(d/(k+".json"))for k in ("exam","repeat")]
    assert a==b and a["hash"]==pin(a["proof"])
    return d,a


def cfg(parent):
    assert deck.audit()==STAMP
    return dict(parent=parent["hash"],deck=STAMP,here=sha(Path(__file__)),
            cases=sha(Path(deck.__file__)),batch=BATCH,engine=str(torch.__version__))


def match(d,parent,j,outputs):
    config=parent["proof"]["cfg"]
    a,b=[earlier.readone(d,"new",j,config,k)for k in ("exam","repeat")]
    assert a["data"]==b["data"]and a["mark"]==parent["proof"]["parts"]["new"][j]
    ids={t:k for k,t in enumerate(deck.prompts(j))}
    maximum=0
    for (pos,n),_,_,_,_ in deck.design(j):
        k=ids[deck.cards(j)["original",pos,n]]
        for m in ARMS:
            x=a["data"]["y"][m][n][pos]
            z=outputs[m][k]
            assert x[0]==z[0],(m,j,pos,n,x,z)
            maximum=max(maximum,abs(x[1]-z[1]),abs(x[2]-z[2]))
    return maximum


def sample(author,p,models,j,rev):
    lines=deck.prompts(j)
    assert len(lines)==4*BATCH
    groups={}
    for k in earlier.v.order(range(4),rev):
        texts=lines[k*BATCH:k*BATCH+BATCH]
        (signals,mask),words,padded=extract(author,p,texts)
        assert mask.sum(1).tolist()==[len(deck.source.words(t))for t in texts]
        assert torch.isfinite(signals).all()
        feature=(signals,None,mask)
        results={a:choice(models[a],feature)for a in earlier.v.order(ARMS,rev)}
        groups[k]=(fingerprint((signals,mask)),words,padded,results)
    return dict(y={a:[q for k in range(4)for q in groups[k][3][a]]for a in ARMS},
           signals=[groups[k][0]for k in range(4)],pieces=sum(v[1]for v in groups.values()),
           padded=sum(v[2]for v in groups.values()),tokens=[len(author.lex.ids(t))for t in lines],
           text=pin(lines))


def verified(d,phase,j,conf):
    q=read(d/f"{phase}_{j}.json")
    assert q["index"]==j and q["config"]==pin(conf)and q["stamp"]==pin(q["data"])
    assert q["data"]["text"]==pin(deck.prompts(j))
    return q


@torch.no_grad()
def run(h,i,phase):
    d=folder(h,i)
    start=time.monotonic()
    guard(d,start)
    original,prior=reference(h,i)
    conf=cfg(prior)
    models,info=train.weights(h,i)
    assert prior["proof"]["cfg"]==earlier.cfg(h,i,info)
    source=prior["proof"]["cfg"]["source"]
    actor,p=fixed(h,i,source)
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    by={}
    total=0
    for j in earlier.v.order(range(len(deck.BLOCKS)),rev):
        guard(d,start)
        parent=verified(d,"exam",j,conf)if rev else None
        f=d/f"{phase}_{j}.json"
        if not f.exists():
            tick=time.monotonic()
            z=sample(actor.author,p,models,j,rev)
            z["drift"]=match(original,prior,j,z["y"])
            if rev:assert z==parent["data"]
            save(f,dict(data=z,stamp=pin(z),index=j,config=pin(conf),ms=round((time.monotonic()-tick)*1.e3)))
        q=verified(d,phase,j,conf)
        if rev:assert q["data"]==parent["data"]
        by[j]=q["stamp"]
        total+=q["ms"]
        assert total<3600000
        if j%4==0:print("SPEECHMARK",i,phase,j,total,q["data"]["drift"],flush=True)
    assert identity(actor)==source["actor"]
    assert all(fingerprint(m.state_dict())==info[a]["rows"][-1]["model"]for a,m in models.items())
    proof=dict(cfg=conf,parts=[by[j]for j in range(len(deck.BLOCKS))])
    file=d/(phase+".json")
    if not file.exists():save(file,dict(proof=proof,stamp=pin(proof)))
    assert read(file)==dict(proof=proof,stamp=pin(proof))
    if rev:assert read(d/"exam.json")==read(file)
    guard(d,start)


if __name__=="__main__":
    setup()
    for i in sys.argv[3:]:run(Path(sys.argv[1]),int(i),sys.argv[2])
