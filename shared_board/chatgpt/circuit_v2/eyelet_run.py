"""EYELET. Examine actual replayed inputs. No changes to the trained circuit or actions."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stencil_run as source
import stencil_meaning as older
from stencil_material import fingerprint,sha,torch,read,save,observations,origin,pin
from eyelet_counts import contrasts,ARMS,IDS,deck
from report import output
import eyelet_counts as public

ROOT="v2eyelet29"
DESIGN="8fc28bb372ea7b481278031b161deef8b4d33b66f7a7822a352cf4e789f3fc61"


def files(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3) and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert all(not (v/".git").exists() for v in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def version():
    return pin([sha(Path(q))for q in (__file__,older.__file__,public.__file__)])


def previous(h,i):
    d=h/older.ROOT/str(i)
    assert d.resolve()==d
    a,b=[read(d/(k+".json"))for k in ("exam","repeat")]
    p=a["proof"]
    assert a["digest"]==b["digest"]==pin(p) and p==b["proof"]
    assert p["deck"]==pin(deck()) and p["code"]==sha(Path(older.__file__))
    return p


def mix(x,valid,spec):
    left=torch.tensor([p[4]for p in spec])
    right=torch.tensor([p[5]for p in spec])
    low,high=x[left],x[right]
    v=valid[left]
    assert torch.equal(valid[right],v)
    end=torch.tensor([p[-1]for p in spec])[:,None]
    start=end-torch.tensor([int(p[0]=="brief")for p in spec])[:,None]
    pos=torch.arange(x.size(1))[None,:]
    zone=(pos>=start)&(pos<=end)
    assert bool(v[zone].all())
    assert not low[:,:,39].count_nonzero()and not high[:,:,39].count_nonzero()
    assert torch.equal(low[:,:,:40][~zone],high[:,:,:40][~zone])
    diff=(low[:,:,40:]-high[:,:,40:]).abs()
    err=diff[pos<start].max().item()
    assert err<=.0001 and not diff[~v].any()
    units=torch.zeros_like(low,dtype=torch.int8)
    units[:,:,:32]=zone.unsqueeze(-1)
    units[:,:,32:39]=2*zone.unsqueeze(-1)
    units[:,:,40:]=4*zone.unsqueeze(-1)+8*((pos>end)&v).unsqueeze(-1)
    select=lambda j:torch.where((units&j)>0,high,low)
    assert torch.equal(select(0),low)
    assert float((select(15)-high).abs().max())<=.0001
    return select,v,err


def compute(models,x,valid,group,previous_values,i,backward):
    select,v,err=mix(x,valid,group)
    data={(a,j):dict(seed=i,arm=a,j=j,change=t[0],form=t[1],op=t[2],y=t[3],
                low=t[4],high=t[5],site=t[6])for a in ARMS for j,t in enumerate(group)}
    marks={}
    for k in IDS[::-1 if backward else 1]:
        signal=select(k)
        marks[k]=fingerprint(signal)
        for a in ARMS[::-1 if backward else 1]:
            z=models[a]((signal,None,v))[0]
            assert z.shape==(64,4)and z.isfinite().all()
            log=(z*1.e6).round().long().tolist()
            chosen=z.argmax(dim=1).tolist()
            for j,(w,c) in enumerate(zip(log,chosen,strict=True)):
                now=data[a,j]
                if k in (0,15):
                    r=previous_values[a,now["low" if not k else "high"]]
                    assert r["choice"]==c and r["quiet"]==now["y"]
                now.update({f"c{k}":c,f"r{k}":w[2]-max(w[:2]+w[3:]),f"d{k}":w[0]-w[1]})
                now.update({f"l{k}_{idx}":value for idx,value in enumerate(w)})
    # Canonicalise insertion order as well as the numerical values.
    result=[dict(sorted(q.items())) for q in data.values()]
    return result,[marks[m]for m in IDS],err


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat") and pin(contrasts())==DESIGN
    t=time.monotonic()
    d=files(h,i)
    def guard():
        assert sum(q.stat().st_size for q in d.iterdir())<32*2**20
        source.guard(d,t,limit=3600)
    guard()
    backward=phase=="repeat"
    program=version()
    prev=previous(h,i)
    home=source.folder(h,i)
    old=source.recall(home,"exam")["proof"]
    assert old==source.recall(home,"repeat")["proof"] and prev["parent"]==pin(old)
    expected,models=source.controls(h,i)
    assert old["config"]==expected and prev["actor"]==pin(expected)
    cfg=expected["cfg"]
    prefix,sensor=source.reader(h,i,cfg)
    actor,receipt=source.source.load(h,i,"joint")
    before=source.identity(actor)
    assert before==cfg["actor"]and receipt["sha"]==cfg["file"]
    assert old["observer"]==fingerprint((prefix.state_dict(),sensor.state_dict()))
    items=[x[-1]for x in deck()]
    packet=source.pack(actor.author,items)
    check=source.check(sensor,prefix,actor.author,items,packet,models)
    assert check==prev["control"] and source.identity(actor)==before
    del actor
    batches=packet["index"].split(32)
    chunks=[None]*len(batches)
    original={(r["arm"],r["n"]):r for r in prev["items"]}
    for j in list(range(len(chunks)))[::-1 if backward else 1]:
        obs=observations(prefix,sensor,packet,batches[j])
        assert fingerprint(obs)==prev["features"][j]
        chunks[j]=obs
        for a in ARMS:
            values=models[a](obs)[0]
            scores=(1.e6*values).round().long().tolist()
            choices=values.argmax(1).tolist()
            for b,(c,w)in enumerate(zip(choices,scores,strict=True)):
                ref=original[a,32*j+b]
                assert c==ref["choice"] and w==[ref["p"+str(k)]for k in range(4)]
        guard()
    x=torch.cat([o[0]for o in chunks])
    valid=torch.cat([o[2]for o in chunks])
    result,marks,err=compute(models,x,valid,contrasts(),original,i,backward)
    assert version()==program
    assert all(fingerprint(net.state_dict())==expected["models"][a]["weights"]for a,net in models.items())
    assert fingerprint((prefix.state_dict(),sensor.state_dict()))==old["observer"]
    proof=dict(seed=i,source=pin(prev),test=DESIGN,code=program,controls=pin(check),
               marks=marks,items=result,change=err)
    if backward:assert read(d/"exam.json")["proof"]==proof
    path=d/(phase+".json")
    assert path.resolve()==path
    if not path.exists():save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t))
    assert read(path)["proof"]==proof
    guard()
    print("EYELET",i,phase,len(result)*16,pin(proof),err,round(time.monotonic()-t,2),flush=True)


def report(h):
    runs=[]
    items=[]
    for i in (1,2,3):
        d=h/ROOT/str(i)
        assert d.resolve()==d
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(phase+".json"))for phase in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"] and pin(p)==x["digest"]==y["digest"]
        assert p["code"]==version() and p["source"]==pin(previous(h,i))
        assert p["test"]==DESIGN and p["seed"]==i
        runs.append(dict(seed=i,source=p["source"],test=DESIGN,code=p["code"],control=p["controls"],
                     prior_e9=round(1.e9*p["change"]),signals=pin(p["marks"]),items=pin(p["items"]),
                     trace=x["digest"],ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
        items.extend(p["items"])
    for name,data in dict(runs=runs,items=items,**public.total(runs,items)).items():
        for n in range(0,len(data),320):
            output(f"eyelet_{name}_{n//320+1:03d}.csv",data[n:n+320])
    public.verify()


if __name__=="__main__":
    source.setup()
    if sys.argv[2]=="report":report(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
