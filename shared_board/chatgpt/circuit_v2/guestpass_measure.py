"""GUESTPASS. Natural inference then isolated, non-authorising counterfactuals."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestpass_fit as fit
from guestpass_fit import c,cell,DECK,pin,read,save,sha,torch,fingerprint,guard,dest
from guestpass_cases import SETS,ALL,TWINS,PROBES
from guestpass_cell import scan


def scripts():
    return dict(fit.scripts(),guestpass_measure=sha(Path(__file__)))


def signals(net,d,p):
    examples=[c.case(d,p,j)for j in range(48)]
    n,={q["first"]for q in examples}
    lines=[q["lines"]for q in examples]
    main=fit.prepare(net,lines,check=True)
    direct=fit.prepare(net,[r[:n+3]+r[n+4:]for r in lines])
    assert torch.equal(main[:n+3],direct[:n+3])
    return n,main,direct


def pair(p):
    for a,z in TWINS:
        if p in (a,z):return z if p==a else a
    return p


def flow(model,arm,data,p):
    n,x,branch=data[p]
    other,u,_=data[pair(p)]
    assert n==other
    power,state,_=scan(model,x,arm)
    direct,fast,_=scan(model,branch,arm)
    assert torch.equal(state[:n+3],fast[:n+3])and torch.equal(power[:n+3],direct[:n+3])
    assert state.abs().max()<=1.00001 and torch.isfinite(state).all()
    _,twin,_=scan(model,u,arm)
    # No evidence transfer. The only changed numbers are this new population.
    exchange=scan(model,x[n+1:],arm,twin[n])[0]
    switch=scan(model,branch[n+3:],arm,twin[n+2])[0]
    own=scan(model,x[n+1:],arm,state[n].clone())[0]
    assert torch.equal(own,power[n+1:])
    if p==pair(p)or arm not in ("carry","fixed"):
        assert torch.equal(exchange,own)and torch.equal(switch,direct[n+3:])
    assert len(own)==5 and len(switch)==2
    levels=torch.cat((power[:n].amax(0,keepdim=True),power[n:],direct[n+3:],exchange,switch),0)
    assert levels.shape==(16,48,1)and 0<=levels.min()and levels.max()<=1.
    # Shape 48 x 16, round separately from the exact decisions.
    return levels.squeeze(-1).t().contiguous(),state


NAMES=("pre","asked","continued","story","cancellation","new","chat","direct","talk",
       "exchange","later","withdraw","fresh","hello","again","greeting")


def items(i,d,p,a,x,state,inputs):
    marks=(x>=.5).long()
    levels=(x*1000000).round().long()
    for j in range(48):
        example=c.case(d,p,j)
        yield dict(seed=i,dataset=d,panel=p,j=j,arm=a,case=pin(example),base=example["key"],
             inputs=fingerprint([w[:,j].contiguous()for w in inputs[1:]]),
             state=fingerprint(state[:,j].contiguous()),
             **dict(zip(NAMES,marks[j].tolist(),strict=True)),
             **dict(zip(("a_"+k for k in NAMES),levels[j].tolist(),strict=True)))


@torch.no_grad()
def measure(home,i,stage):
    start=time.monotonic()
    guard(home,start)
    root=dest(home,i)
    net,stamp=fit.parent(home,i)
    models={a:fit.load(home,i,a,stamp)[0]for a in c.ARMS}
    keys={a:fingerprint(m.state_dict())for a,m in models.items()}
    models.update(off=models["now"],fixed=models["now"],cut=models["carry"])
    rev=stage=="repeat"
    order=lambda spec:spec[::-1]if rev else spec
    output={}
    for d in order(SETS):
        data={p:signals(net,d,p)for p in order(ALL)}
        for p in order(ALL):
            for a in order(PROBES):
                x,state=flow(models[a],a,data,p)
                output[d,p,a]=list(items(i,d,p,a,x,state,data[p]))
        guard(home,start)
    records=[r for d in SETS for p in ALL for a in PROBES for r in output[d,p,a]]
    assert all(fingerprint(models[a].state_dict())==w for a,w in keys.items())
    assert fingerprint(net[0].state_dict())==stamp["floor"]and fingerprint(net[1].state_dict())==stamp["gate"]
    proof=dict(seed=i,deck=DECK,source=stamp,scripts=scripts(),keys=keys,items=records)
    mark=pin(proof)
    if rev:assert read(root/"exam.json")["proof"]==proof
    f=root/(stage+".json")
    if f.exists():assert read(f)["proof"]==proof
    else:save(f,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start))
    guard(home,start)
    print("GUESTPASS",i,stage,len(records),mark[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for k in sys.argv[3:]:measure(Path(sys.argv[1]),int(k),sys.argv[2])
