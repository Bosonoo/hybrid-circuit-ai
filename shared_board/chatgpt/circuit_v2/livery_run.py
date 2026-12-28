"""LIVERY. Evaluate the whole combinations table without changing a weight or opening."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pennon_run as base
import livery_counts as pub
from livery_counts import pin,group,ALL,ARMS,base as openings,anchors,masks,buckets,rows,AXES
from pennon_run import sha,read,save,load,torch,fingerprint,cell,setup,prepared,Floor
ROOT="v2livery29"
DECK="2f1d87863ff6234025114f5f39cb1345268454fa1c569fce813ba5126ebeb295"


def code():return dict(source=pin(base.code()),script=sha(Path(__file__)),count=sha(Path(pub.__file__)))


def folder(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((k/".git").exists()for k in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(h,d,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(q.stat().st_size for q in d.rglob("*")if q.is_file())<256*2**20


def choice(net,obs):
    v=net(obs)[0]
    a,b=v.topk(2,1).values.unbind(1)
    assert v.isfinite().all()
    return torch.stack((v.argmax(1),((a-b)*1.e6).round().long(),((v[:,0]-v[:,1])*1.e6).round().long()),1).tolist()


def match(i,labels,raw):
    tally=0
    for arm,block in buckets((r for r in rows("commands","truss")if r["seed"]==i and r["arm"]in ARMS),"arm").items():
        for (f,a,b,j),r in anchors({(z["scenario"],z["family"],z["j"]):z for z in block}):
            key=f,a,b
            sample=raw[key][arm[0]]
            assert r["messages"]==labels[key][j]
            for name,field in zip(AXES,sample,strict=True):
                assert field[j]==[r[name+"_"+v]for v in ("decision","gap","lead")]
            tally+=1
    assert tally==len(ARMS)*288
    return tally


def project(i,labels,raw):
    checks=match(i,labels,raw)
    collection=[]
    assert pin([pin(group(*key))for key in ALL])==DECK
    for arm in ARMS:
        for key in ALL:
            f,a,b=key
            value=raw[key][arm]
            collection.append(dict(seed=i,arm=arm,family=f,frame=a,verb=b,lines=pin(labels[key]),
                                   outputs=pin(value),**masks(value)))
    return checks,collection


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=folder(h,i)
    guard(h,d,t)
    src,r=prepared(h,i)
    floor=Floor(h,out,i)
    old,_=floor.contact(floor.empty(24),floor.surface.lines([x["start"]for x in openings()]))
    anchor=fingerprint(old)
    assert floor.mark==src["cfg"]["base"]and {anchor}=={q["original"]for q in src["conflict"]}
    nets={a:load(h,i,a)[0]for a in ARMS}
    assert all(fingerprint(net.state_dict())==src["cfg"]["model"][a]for a,net in nets.items())
    cfg=dict(seed=i,source=r["exam"],deck=DECK,anchor=anchor,code=code(),engine=str(torch.__version__))
    reverse=phase=="repeat"
    def order(seq):return list(seq)[::(-1 if reverse else 1)]
    path=d/(phase+".json")
    assert path==path.resolve()
    if not path.exists():
        groups={};codes={}
        for k,key in enumerate(order(ALL)):
            g=group(*key)
            codes[key]=pin(g)
            v={a:[None]*4 for a in ARMS}
            for j in order(range(4)):
                obs=cell.observe(floor.layer,floor.surface.lines([x[j]for x in g]),old[0])
                for name in order(ARMS):v[name][j]=choice(nets[name],obs)
            groups[key]=v
            if (k+1)%180==0:
                print("LIVERY",phase,i,k+1,round(time.monotonic()-t,1),flush=True)
                guard(h,d,t)
        assert pin([codes[k]for k in ALL])==DECK
        assert anchor==fingerprint(old)and floor.digest()==floor.mark["weights"]
        assert all(fingerprint(net.state_dict())==src["cfg"]["model"][a]for a,net in nets.items())
        data=dict(cfg=cfg,groups=[groups[k]for k in ALL])
        if reverse:assert read(d/"exam.json")["proof"]==data
        save(path,dict(proof=data,stamp=pin(data),seconds=time.monotonic()-t))
    y=read(path)
    assert y["proof"]["cfg"]==cfg and pin(y["proof"])==y["stamp"]
    if reverse:assert read(d/"exam.json")["proof"]==y["proof"]
    print("LIVERY",phase,i,y["stamp"],round(y["seconds"],2))
    guard(h,d,t)


def report(h):
    from report import output
    labels={k:[pin(l)for l in group(*k)]for k in ALL}
    items=[];runs=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"repeat.json").exists():continue
        d=folder(h,i)
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        r=x["proof"]
        assert r==y["proof"]and x["stamp"]==pin(r)==y["stamp"]
        cfg=r["cfg"]
        assert cfg["seed"]==i and cfg["code"]==code()and cfg["engine"]==str(torch.__version__)and cfg["deck"]==DECK
        hits,block=project(i,labels,dict(zip(ALL,r["groups"],strict=True)))
        runs.append(dict(seed=i,code=pin(code()),deck=DECK,exam=cfg["source"],anchor=cfg["anchor"],
                   anchors=hits,messages=len(ALL)*24*4,items=pin(block),mark=x["stamp"],again=sha(d/"repeat.json"),
                   ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
        items.extend(block)
    for k,v in dict(runs=runs,items=items,**pub.total(runs,items)).items():
        for j in range(0,len(v),960):output(f"livery_{k}_{j//960+1:03d}.csv",v[j:j+960])
        assert list(rows(k,"livery"))==v,k
    pub.verify()


if __name__=="__main__":
    setup()
    if sys.argv[3]=="grade":report(Path(sys.argv[1]))
    else:
        for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
