"""FLYROT. Do consistent changes of identity move a non-spatial answer?"""
from pathlib import Path
from time import monotonic
import sys,json,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import flyfold_run as base
from flyfold_run import d,seal,lib

ARMS=("local","slots","hybrid","islands","tied")
GROUPS={"transfer":128,"fresh":32,"double":32}
ROUTES={"ordinary":(0,1,2,3,4,5),"round":(2,3,4,5,0,1),"one":(1,0,2,3,4,5),
        "two":(0,1,3,2,5,4),"coherent":(1,0,2,3,4,5)}


def site(root,i):return root/f"v2flyrot{i}"


def code():return {**base.codes(),"flyrot":seal(Path(__file__).read_bytes())}


def get(p):return json.loads(p.read_bytes())


def restore(root,i,a):
    p=base.site(root,i)/a
    v=get(p/"fit.json")["proof"]
    assert get(p/"repeat.json")["proof"]==v and (i,a)==(v["seed"],v["arm"])
    assert v["code"]==base.codes() and v["version"]==str(torch.__version__)
    f=(p if a in base.c.NEW else base.old.site(root,i,a))/"final.pt"
    assert v["weights"]==seal(f.read_bytes())
    model=base.c.make(a,i)
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    assert v["last"]==lib.digest(model)
    return model.eval().requires_grad_(False),v


def scenario(n,route):
    # Map an original identity to an input lane. Undo the map on the logits.
    m=ROUTES[route]
    assert sorted(m)==list(range(6))
    inverse=[m.index(z) for z in range(6)]
    q=d.c.PAIRS
    def pair(event):
        j=q.index(tuple(sorted(m[k]for k in q[event%15])))
        return j+15*(event//15)
    if route!="round":assert {pair(i)for i in d.c.HIDDEN}==d.c.HIDDEN
    paths=[tuple(pair(v)for v in vec)for duo in d.pairs(n)[:GROUPS[n]]for vec in duo]
    x,y,e=d.c.streams(list(m)*len(paths),[s for s in paths for _ in range(6)])
    u,v,t=d.panel(n)
    ncases=x.shape[1]
    channels=inverse+[j+6 for j in inverse]+list(range(12,16))
    assert torch.equal(u[:,:ncases,channels],x)
    assert torch.equal(torch.tensor(inverse)[y],v[:,:ncases])and t==e
    return x,v[:,:ncases],e


def matching(model,route):
    if route!="coherent"or model.width==7:return model
    m=ROUTES[route]
    indices=[3*m.index(z)+j for z in range(6)for j in range(3)]
    out=copy.deepcopy(model)
    out.back.copy_(model.back[indices])
    out.out.copy_(model.out[:,indices])
    assert torch.equal(out.out[:,indices],model.out)
    assert torch.equal(out.back[indices],model.back)
    return out


def trial(model,n,route):
    t=monotonic()
    x,y,e=scenario(n,route)
    m=matching(model,route)
    q,s=m.flow(x)
    l=q[:,:,list(ROUTES[route])]
    assert torch.isfinite(s).all()and torch.isfinite(l).all()
    return l,y,e,dict(route=route,data=seal(x),trace=seal(q,s),labels=seal(y),ticks=len(q)),monotonic()-t


def grade(l,y,e,baseline):
    change=(l-baseline).abs().amax(-1)
    shift=change>1.e-4
    ticks=torch.arange(len(l))[:,None].expand_as(change)
    earliest=torch.where(shift,ticks,len(l)).amin(0)
    z=l[e[-1]]
    ordered=z.topk(2,-1).values
    rival=z.clone()
    rival.scatter_(1,y[-1,:,None],-torch.inf)
    margin=z.gather(1,y[-1,:,None])[:,0]-rival.amax(1)
    pred=d.pulse.score(z)
    assert (margin>1.e-6).sum().item()==sum(a=="abcdef"[b]for a,b in zip(pred,y[-1].tolist(),strict=True))
    return dict(answers=pred,first=earliest.tolist(),gap=margin.tolist(),
          lead=(ordered[:,0]-ordered[:,1]).tolist(),maximum=change.amax(0).tolist())


def measure(root,i,a,rev,fixture):
    net,v=restore(root,i,a)
    p=base.site(root,i)/a
    run=dict(model=v["last"],file=v["weights"],epoch=seal((p/"fit.json").read_bytes()),
          replay=seal((p/"repeat.json").read_bytes()),panels={})
    elapsed={}
    for n in (reversed(GROUPS)if rev else GROUPS):
        echo,_=base.evaluate(net,n,None)
        assert echo==v["panels"][n]
        seq=run["panels"][n]={}
        base_l,truth,ends,_record,_seconds=trial(net,n,"ordinary")
        before=echo["answers"][:base_l.shape[1]]
        assert d.pulse.score(base_l[ends[-1]])==before
        for route in (reversed(ROUTES)if rev else ROUTES):
            l,y,e,record,cost=trial(net,n,route)
            assert torch.equal(y,truth)and e==ends
            if route=="ordinary":assert torch.equal(l,base_l)and record==_record
            data=grade(l,y,e,base_l)
            seq[route]=dict(record,**data)
            elapsed[n+"_"+route]=cost
        if fixture:break
    assert lib.digest(net)==v["last"]
    return run,elapsed


def run(root,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay")and i in (1,2,3)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    t0=monotonic()
    rev=phase=="replay"
    out=dict(seed=i,scripts=code(),info={})
    costs={}
    for a in (reversed(ARMS)if rev else ARMS):
        run,cost=measure(root,i,a,rev,phase=="check")
        out["info"][a]=run
        costs[a]=cost
        print("FLYROT",i,phase,a,round(monotonic()-t0,2),flush=True)
    if phase=="check":return
    p=site(root,i)
    p.mkdir(exist_ok=True)
    if rev:assert get(p/"exam.json")["proof"]==out
    f=p/(phase+".json")
    if f.exists():assert get(f)["proof"]==out
    else:lib.save(f,dict(proof=out,times=costs,seconds=monotonic()-t0))


if __name__=="__main__":
    with torch.no_grad():run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
