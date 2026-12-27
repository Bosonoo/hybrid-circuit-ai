"""LINESCAN. Frozen 52M components and examiner-only query decoders."""
from pathlib import Path
import sys,time,math,shutil,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import seafold_wire as w
import grover_run as g
import tramline_cases as c
from worldschool_balance import encoder
import test_linescan_public as s


def site(root,i,a):
    return root/f"v2linescan{i}"/a


def yes(path,expected):
    assert w.digest(path)==expected


def source(home,i,a):
    d=c.directory(home,i,a)
    f=w.read(d/"fit.json")
    cfg=f["config"]
    for k,v in cfg["programs"].items():yes(Path(__file__).with_name(k+".py"),v)
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==c.DECK
    assert cfg["model"]==w.stamp(w.code())and cfg["parent"]==w.PARENTS[i-1]
    x=w.read(d/"exam.json")["proof"]
    y=w.read(d/"repeat.json")["proof"]
    assert x==y and f["tape"]==w.read(d/"pre.json")["tape"]and len(f["tape"])==10
    assert x["ref"]["fit"]==w.digest(d/"fit.json")and x["ref"]["whole"]==f["whole"]
    for n in s.POINTS[1:]:
        t=w.read(d/f"step{n}.json")
        assert t["config"]==w.stamp(cfg)and t["step"]==n
        assert t["curve"]==w.stamp(f["curve"][:1+n//25])
        yes(d/f"step{n}.pt",t["file"])
    ids=encoder(home)
    letters=c.stations(ids)
    assert c.c.seal(letters)==cfg["alphabet"]
    token=[]
    for j in range(4):
        allq=[c.pack(ids,k,j)for k in (0,1,2)]
        assert x["stages"][str(j)]["question"]==c.c.seal(allq[2])
        queries=sum(allq,[])
        total=sum((list(seq)for seq in c.seats()),[])
        assert len({tuple(q)for q in queries})==529
        token.append(dict(form=j,rows=len(queries),width=len(queries[0]),
            shared=sum(int(letters[f]in line)for line,(f,*_)in zip(queries,total,strict=True)),
            any_stop=sum(any(k in letters for k in line)for line in queries),
            single=sum(line.count(0)==1 for line in queries),codes=c.c.seal(queries)))
        if not j:deck=torch.tensor(queries)
    config=dict(seed=i,arm=a,parent=cfg["parent"],whole=f["whole"],
        fixed=cfg["fixed"],fit=x["ref"]["fit"],exam=w.digest(d/"exam.json"),
        replay=w.digest(d/"repeat.json"),gold=c.DECK,earlier=w.digest(d/"step100.pt"),
        final=w.digest(d/"step32000.pt"),version=str(torch.__version__),
        sources={j:g.sha(Path(__file__).with_name(j+".py"))for j in
                 ("linescan_run","test_linescan_public","grover_run","grover_cases","seafold_wire",
                  "worldschool_balance","tramline_cases")})
    raw=x["stages"]["0"]["reply"]
    return d,config,token,deck,letters,[(u[0],u[1])for u in raw]


def observe(model,tokens):
    chunks={k:[]for k in s.SITES}
    def keep(k,v):
        assert v.shape[1:]==(10,640)
        chunks[k].append(v[:,-1].contiguous())
    def capture(j):
        def hook(m,x,z):keep(j,z[0])
        return hook
    net=model.base
    hooks=[net.layers[0].register_forward_hook(capture("first")),
           net.layers[5].register_forward_hook(capture("sixth")),
           net.layers[11].register_forward_pre_hook(lambda m,x:keep("incoming",x[0])),
           net.intensity.register_forward_pre_hook(lambda m,x:keep("lexical",x[0]))]
    predicted=[]
    try:
        for group in tokens.split(24):
            logits=model(group)[0][:,-1]
            assert logits.shape==(len(group),4096)and torch.isfinite(logits).all()
            top=logits.topk(2).values
            predicted.extend(zip(logits.argmax(1).tolist(),(top[:,0]-top[:,1]<=.000001).int().tolist()))
    finally:
        for hook in hooks:hook.remove()
    return {k:torch.cat(rows)for k,rows in chunks.items()},predicted


def energy(x,y):
    """Fractions of full-deck centred variation in balanced group means."""
    assert x.shape==(529,640)and torch.isfinite(x).all()
    v=x.double()-x.double().mean(0)
    total=v.square().sum()
    assert total>0
    def part(index):
        assert torch.all(index.bincount()==23)
        z=v.new_zeros((23,v.size(1))).index_add_(0,index,v)/23
        return (z.square().sum()*23/total).item(),z[index]
    groups=[part(index)for index in y.T]
    diff=v-sum(a for _,a in groups)
    residual=(diff.square().sum()/total).item()
    fractions=[p for p,g in groups]
    assert abs(sum(fractions)+residual-1)<1.e-9
    inverse=torch.zeros((23,23),dtype=torch.long)
    inverse[y[:,0],y[:,1]]=y[:,2]
    rng=random.Random(187103)
    randoms=[]
    for j in range(23):
        order=torch.tensor(rng.sample(range(23),23))
        false=inverse[y[:,0],order[y[:,1]]]
        randoms.append(part(false)[0])
    return dict(zip(("from_stop","service","target","other","random"),
                    fractions+[residual,sum(randoms)/23],strict=True))


def probe(x,y):
    v=x.double()
    z=v-v[:300].mean(0)
    z=z/z[:300].square().sum(1).mean().sqrt()
    k=z@z[:300].T
    # Fixed row permutation, preserving every marginal.
    perm=torch.tensor(random.Random(538103).sample(range(300),300))
    Y=torch.nn.functional.one_hot(y[:300],23).double().flatten(1)
    both=torch.cat([Y,Y[perm]],1)
    bias=both.mean(0)
    result=[]
    for penalty in s.RIDGE:
        lhs=k[:300]+penalty*torch.eye(300,dtype=torch.double)
        coeff=torch.linalg.solve(lhs,both-bias)
        assert float((lhs@coeff-(both-bias)).abs().max())<1.e-6
        val=(k@coeff+bias).reshape(529,2,3,23)
        assert torch.isfinite(val).all()
        top=val.topk(2).values
        code=val.argmax(-1).masked_fill(top[...,0]-top[...,1]<=1.e-6,23)
        for order in range(2):
            for j,target in enumerate(s.TARGETS):
                for split,a,b in s.SPLITS:
                    names=code[a:b,order,j]
                    result.append(dict(which=target,penalty=round(1000*penalty),permuted=order,
                         split=split,choices=s.pack(names.tolist()),hits=int(names.eq(y[a:b,j]).sum())))
    return result


@torch.no_grad()
def run(home,i,a,phase):
    assert i in (1,2,3)and a in c.ARMS and phase in ("exam","repeat")
    t0=time.monotonic()
    assert shutil.disk_usage(home).free>17*2**30 and not any((p/".git").exists()for p in (home,*home.parents))
    d,cfg,counts,inputs,letters,reference=source(home,i,a)
    dest=site(home,i,a)
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/(phase+".json")
    if path.exists():
        assert w.read(path)["config"]==cfg
        print("verified prior",i,a,phase)
        return
    loc=home/f"v2seafoldcourse{i}"
    meta=w.prepare(loc,"cpu")
    assert meta["weights"]==cfg["parent"]
    net=w.build(loc,meta,"cpu",False).requires_grad_(False).eval()
    assert w.flat(net)==cfg["parent"]
    part=net.base.layers[-1]
    assert w.flat(net,part)==cfg["fixed"]
    original={k:v.detach().clone()for k,v in part.state_dict().items()}
    y=torch.tensor(sum((list(rows)for rows in c.seats()),[]))
    record=dict(token=counts,checks={},cells=[],decode=[])
    rows=record["checks"]
    for j in (s.POINTS if phase=="exam"else reversed(s.POINTS)):
        if j==0:part.load_state_dict(original,strict=True)
        else:
            body=torch.load(d/f"step{j}.pt",map_location="cpu",weights_only=True)
            assert body["at"]==j and w.stamp(body["method"])==w.read(d/f"step{j}.json")["config"]
            part.load_state_dict(body["model"],strict=True)
            del body
            assert w.flat(part)==w.read(d/f"step{j}.json")["trained"]
        assert w.flat(net,part)==cfg["fixed"]
        if j in (0,32000):assert w.flat(net)==cfg["parent"if j==0 else "whole"]
        taps,chosen=observe(net,inputs)
        def mask(u):return [23 if tie else letters.index(id_)if id_ in letters else 24 for id_,tie in u]
        codes=mask(chosen)
        different=sum(x!=v for x,v in zip(chosen[415:],reference,strict=True))
        rows[str(j)]=dict(step=j,output=s.pack(codes),old=s.pack(mask(reference)),different=different,
            held=sum(x==v for x,v in zip(codes[415:],y[415:,2].tolist(),strict=True)))
        for k in s.SITES:
            x=taps[k]
            stats=energy(x,y)
            record["cells"].append(dict(step=j,site=k,signature=g.digest(x),**stats))
            record["decode"].extend(dict(step=j,site=k,**v)for v in probe(x,y))
        print("LINESCAN",i,a,j,rows[str(j)]["held"],different,round(time.monotonic()-t0,2),flush=True)
    for k in s.SITES[:-1]:
        assert len({r["signature"]for r in record["cells"]if r["site"]==k})==1
    for k in ("cells","decode"):record[k].sort(key=lambda v:v["step"])
    if phase=="repeat":assert record==w.read(dest/"exam.json")["proof"]
    g.save(path,dict(config=cfg,proof=record,seconds=time.monotonic()-t0))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in sys.argv[3:]:
        i,a=spec.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
