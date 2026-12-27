"""TRACELEVEL. Compare the same station through each writer's real electrical path."""
import math,hashlib,json,sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import switchpoint_scores as published
import carriage_run as carriage

CORE=("input","deposit","stop","reading","reply")
FAMILIES=("before","after")


def measure(block,left,right):
    x=np.asarray(block,dtype=np.float64)
    assert x.ndim==2 and x.shape[0]==23 and np.isfinite(x).all()
    norm=np.linalg.norm(x,axis=1)
    centered=x-x.mean(0)
    v=np.maximum(0,np.linalg.eigvalsh(centered@centered.T))
    rank=(v.sum()**2)/(v@v)if v.sum()>0 else 0.
    def distances(i,j):
        a,b=x[i],x[j]
        u,v=norm[i],norm[j]
        d=np.linalg.norm(a-b,axis=1)
        angle=1-(a*b).sum(1)/np.maximum(u*v,1e-12)
        return d,2*d/np.maximum(u+v,1e-12),angle
    d,r,g=distances(left,right)
    p,q,t=distances(*np.triu_indices(23,1))
    return dict(rank=float(rank),width=x.shape[-1],level=float(np.median(norm)),
      mean_delta=float(p.mean()),all_gap=float(np.median(p)),all_rel=float(np.median(q)),
      all_cos_distance=float(np.median(t)),gap=float(np.median(d)),rel=float(np.median(r)),
      cos_distance=float(np.median(g))),d


def contrasts(i,a):
    import routebook_cases as c
    groups={c1["j"]:c1 for g in c.full()for c1 in g if c1["part"]==2 and
                c1["service"]==0 and c1["flip"]==0}
    rows=[v for v in published.rows("switchpoint_items") if
          (v["format"],v["seed"],v["arm"],v["phase"],v["group"])==("known",str(i),a,"station","writing")]
    assert len(groups)==12 and len(rows)==48
    idx={k:{float(v["absolute"])for v in rows if int(v["j"])==k}for k in groups}
    assert all(len(q)==1 for q in idx.values())
    return tuple(np.array([q[n]for k,q in sorted(groups.items())])for n in ("correct","opposite"))+(
          np.array([next(iter(idx[k]))for k in sorted(idx)]),)


def pattern(net,tokens):
    import torch
    letters=torch.tensor(tokens).long()[:,None]
    n=len(letters)
    def steps(keys):
        stream=torch.cat((torch.tensor(keys).expand(n,-1),letters,
             torch.tensor([3,1,tokens[2],tokens[5],3,2]).expand(n,-1)),dim=1)
        x=net.embedding(stream)*math.sqrt(net.d)
        signals,stored=net.trace(x,stream,net.trace.initial(n))
        cut=len(keys)+2
        _,st=net.trace(x[:,:cut],stream[:,:cut],net.trace.initial(n))
        # Only the assistant's station has been deposited through the whole line.
        assert torch.allclose(stored[0],st[0],rtol=1e-6,atol=1e-6)and st[0].shape==(n,128)
        assert all((k[0]==k).all()for k in st[1:])
        z=dict(input=x[:,len(keys)],deposit=st[0],stop=signals[:,cut-1],
               reading=signals[:,cut],reply=signals[:,-1])
        return {k:v.contiguous().detach().numpy()for k,v in z.items()}
    x=steps([0,1,3,2])
    y=steps([0,1,tokens[7],tokens[6],tokens[2],3,2])
    for k in CORE:assert np.allclose(x[k],y[k],rtol=1e-6,atol=1e-6)
    return x


def case(src,out,i,a):
    import seafold_wire as w
    import tramline_cases as c
    import torch
    from worldschool_balance import encoder
    from study_yielding import Cooperative
    d=carriage.location(out,i,a)
    earlier=w.read(d/"exam.json")["proof"]
    assert earlier==w.read(d/"repeat.json")["proof"]
    check=earlier["ref"]
    left,right,expected=contrasts(i,a)
    root=src/f"v2seafoldcourse{i}"
    info=w.prepare(root,"cpu")
    assert info["weights"]==w.PARENTS[i-1]and info["seed"]==i
    net=w.build(root,info,"cpu").eval().requires_grad_(False)
    part=w.select(net)
    if a=="after":
        f,pin=carriage.cache.pin(out,"homeroom",i,"review")
        assert pin==check["parent"]
        with Cooperative(f)as h:raw=h.read()
        carriage.cache.verify(raw,pin)
        old=w.load_flat
        try:
            carriage.cache.local_wire(w,f,raw)
            w.load_flat(f,net,w.AMOUNT,pin)
        finally:w.load_flat=old
        del raw
    assert check["parent"]==w.flat(net) and check["fixed"]==w.flat(net,part)
    assert w.digest(d/"fit.json")==check["fit"]
    w.load_flat(d/"changed.f32",part,w.CHANGE,check["changed"])
    assert w.flat(net)==check["whole"]
    tokens=c.stations(encoder(src))
    assert len(tokens)==23
    with torch.no_grad():values=pattern(net,tokens)
    tag=dict(seed=i,arm=a,model=check["whole"])
    stats,weights,pairs=[],[],[]
    for family,layer in (("writing",net.trace),("request",net.goal)):
        for name,q in layer.named_parameters():
            t=q.detach().double()
            weights.append(dict(**tag,part=family,parameter=name,count=q.numel(),
                              norm=t.norm().item(),rms=t.square().mean().sqrt().item()))
    for stage,arr in values.items():
        summary,distance=measure(arr,left,right)
        stats.append(dict(**tag,stage=stage,**summary))
        for j,error in enumerate(distance):
            pairs.append(dict(**tag,stage=stage,j=j,difference=float(error),
                   measured=float(expected[j]) if stage=="deposit"else ""))
        if stage=="deposit":assert np.allclose(distance,expected,atol=.0001,rtol=.001)
    return dict(stats=stats,weights=weights,pairs=pairs)


def verify():
    entries={doc["parent"] for doc in published.rows("switchpoint_runs")}
    all_rows={k:list(published.rows("tracelevel_"+k))for k in ("stats","weights","pairs")}
    assert all_rows["stats"]
    for k,v in all_rows.items():assert all(q["model"] in entries for q in v)
    for model in {q["model"] for q in all_rows["stats"]}:
        choices=[q for q in all_rows["stats"]if q["model"]==model]
        assert len(choices)==5 and {q["stage"]for q in choices}==set(CORE)
        for q in choices:
            distances=[v for v in all_rows["pairs"]if v["model"]==model and v["stage"]==q["stage"]]
            assert len(distances)==12 and {int(t["j"])for t in distances}==set(range(12))
            assert math.isclose(np.median([float(t["difference"])for t in distances]),float(q["gap"]))
            assert 0.99<=float(q["rank"])<=22.0001 and 0<=float(q["rel"])<=2.0001
            if q["stage"]=="deposit":
                for u in distances:
                    assert math.isclose(float(u["difference"]),float(u["measured"]),rel_tol=.001,abs_tol=.0001)
        for family in ("request","writing"):
            subset=[q for q in all_rows["weights"] if q["model"]==model and q["part"]==family]
            assert len(subset)==7 and sum(int(x["count"])for x in subset)==213504
            for t in subset:assert math.isclose(float(t["norm"]),float(t["rms"])*math.sqrt(int(t["count"])))
        print(choices[0]["seed"],choices[0]["arm"],[(q["stage"],round(float(q["gap"]),4),
              round(float(q["rank"]),2))for q in choices])


def emit(src,out,tags):
    import report
    tables=("stats","weights","pairs")
    for tag in tags:
        i,a=tag.split("/")
        result=case(src,out,int(i),a)
        dest=out/f"v2tracelevel{i}"/a
        assert dest.resolve()==dest and dest.is_relative_to(out)
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/"result.json"
        doc=dict(tables=result,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if not path.exists():
            with path.open("xb")as f:f.write(json.dumps(doc,sort_keys=True,allow_nan=False).encode())
        assert json.loads(path.read_bytes())==doc
    kept={k:[]for k in tables}
    for i in (1,2,3):
        for a in FAMILIES:
            f=out/f"v2tracelevel{i}"/a/"result.json"
            if f.exists():
                saved=json.loads(f.read_bytes())
                assert saved["source"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                for k in tables:kept[k].extend(saved["tables"][k])
    assert all(kept.values())
    for k,v in kept.items():report.output(f"tracelevel_{k}_001.csv",v)
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:verify()
    else:emit(*map(Path,sys.argv[1:3]),sys.argv[3:])
