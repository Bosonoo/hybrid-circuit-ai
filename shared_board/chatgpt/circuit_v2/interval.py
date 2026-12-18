"""Read out elapsed time on the already trained, stationary CFB core.

The sensor experiment is a silent character port. Nothing from the scorer
or timer goes into the next tick. Both arms use identical CFB parameters.
"""
from io import BytesIO
import numpy as np
import torch

from core import Charge,S
from release import legacy


SCHEDULES=("20ms","10ms","25ms","jitter7","jitter8")
CUES=("s","t","Hello.s")
SOURCES={"jitter7":20031001,"jitter8":20051003}


def schedule(kind):
    if kind not in SOURCES:
        assert kind in SCHEDULES
        ms=int(kind[:-2])
        return np.full(3000//ms,ms,dtype=int)
    rng=np.random.default_rng(SOURCES[kind])
    times=[]
    for j in range(30):
        n=int(rng.integers(3,int(kind[-1])+1))
        durations=5+rng.multinomial(100-5*n,np.ones(n)/n)
        times.extend(durations.tolist())
    return np.array(times,dtype=int)


def start(core,cue):
    ids=torch.as_tensor(legacy().dw.encode(cue),dtype=torch.long)[None]
    assert ids.shape[1]==len(cue)
    s,_,_=core(torch.zeros(1,len(cue),160),core.initial(1),ids,torch.ones_like(ids,dtype=torch.bool))
    return s


def hold(core,state,scale):
    # The same layer equation as the native core. scale=1 is the original
    # four 5 ms integration steps. No transfer of the absolute wall time.
    n=len(state.v1)
    assert scale.shape==(n,1,1)
    u=state.v_in[:,None].expand(n,S+1,-1)
    a=state.v1[:,None].expand(n,S+1,-1)
    left=[core.gates(u,0),core.gates(a,1)]
    blank=core.mix(u.new_zeros(n,1,160)).chunk(2,-1)
    b=core.layer(2,left,state.v2,blank[0],strobe=scale)
    keys,links,key,last=core.memory(a,b,state)
    left.extend((core.gates(b,2),core.gates(keys.repeat_interleave(S,1),5)))
    c=core.layer(3,left,state.v3,strobe=scale)
    left.append(core.gates(c,3))
    d=core.layer(4,left,state.v4,blank[1],strobe=scale)
    left.append(core.gates(d,4))
    out=core.layer(5,left,state.vo,strobe=scale)
    after=Charge(u[:,-1],a[:,-1],b[:,-1],c[:,-1],d[:,-1],out[:,-1],links,key,last)
    return after,out[:,S::S]*core.cfb.beta.float(),d[:,S::S]


def save(state):
    fp=BytesIO()
    torch.save(tuple(state),fp)
    fp.seek(0)
    return Charge(*torch.load(fp,map_location="cpu",weights_only=True))


def gap(a,b):
    if isinstance(a,tuple):
        return max(gap(x,y) for x,y in zip(a,b,strict=True))
    return float((a-b).abs().max())


def collect(core,kind):
    dt=schedule(kind)
    times=np.cumsum(dt)
    conditions=[(cue,mode) for cue in CUES for mode in ("base","physical")]
    starts={cue:start(core,cue) for cue in CUES}
    state=Charge(*(torch.cat(xs) for xs in zip(*(starts[cue] for cue,_ in conditions),strict=True)))
    first=state
    history=[]
    neutral=restart=0.
    snap=None
    for j,tick in enumerate(dt.tolist()):
        scale=torch.tensor([1. if mode=="base" else tick/20. for _,mode in conditions]).view(-1,1,1)
        compare=(kind=="20ms" or j==0)
        if compare:
            ordinary=core(state.v1.new_zeros(len(conditions),1,160),state)
            candidate=hold(core,state,torch.ones_like(scale))
            neutral=max(neutral,gap(candidate,ordinary))
        state,_,v=hold(core,state,scale)
        if snap is not None:
            snap,y,x=hold(core,snap,scale)
            restart=max(restart,gap(snap,state),gap(x,v))
        if times[j]==900:
            snap=save(state)
        history.append(v[:,0].double())
    assert snap is not None and restart==0. and neutral<=1.e-6
    drift=max(gap(first.links,state.links),gap(first.lkey,state.lkey),
              gap(first.v1,state.v1),gap(first.v_in,state.v_in))
    assert drift==0.
    volt=torch.stack(history,1)
    assert torch.isfinite(volt).all()
    return dict(times=times,conditions=conditions,trace=volt,
                proof=dict(schedule=kind,frames=len(dt),minimum=int(dt.min()),maximum=int(dt.max()),
                           neutral=neutral,restart=restart,drift=drift))


def learn(values,milliseconds):
    assert values.ndim==2 and len(values)==len(milliseconds)
    select=(milliseconds%100==0)&(milliseconds<=2000)
    x=values[select]
    target=torch.tensor(milliseconds[select]/1000,dtype=torch.double)
    assert len(x)==20
    centre=x.mean(0)
    x=x-centre
    g=x@x.T
    ridge=max(1.e-12,1.e-8*float(g.diagonal().mean()))
    weight=x.T @ torch.linalg.solve(g+ridge*torch.eye(len(g),dtype=x.dtype),target-target.mean())
    bias=float(target.mean()-centre@weight)
    return weight,bias,ridge


def judge(pred,times):
    def crossing(t):
        js=np.flatnonzero(pred>=t)
        return int(times[js[0]]) if len(js) else None
    points=np.flatnonzero(times%100==0)
    assert len(points)==30
    samples=pred[points]
    errors=np.abs(samples-times[points])
    rounded=np.floor(samples/100+.5)
    match=rounded==np.arange(1,31)
    goals=list(range(200,1801,200))
    fired=[crossing(t) for t in goals]
    delta=[y-t if y is not None else None for y,t in zip(fired,goals,strict=True)]
    score=dict(familiar=int(match[:20].sum()),long=int(match[20:].sum()),
               mae=float(errors[:20].mean()),late_mae=float(errors[20:].mean()),
               exact=delta.count(0),within=sum(v is not None and abs(v)<=20 for v in delta),
               never=delta.count(None),falls=int((np.diff(pred)<-1.e-6).sum()))
    return dict(**score,estimates=samples.tolist(),crossings=fired)


def assess(records):
    x=records["20ms"]
    w,b,r=learn(x["trace"][0],x["times"])
    rows=[]
    for key,data in records.items():
        predicted=(1000*(data["trace"]@w+b)).numpy()
        for i,(cue,mode) in enumerate(data["conditions"]):
            q=judge(predicted[i],data["times"])
            passed=(q["familiar"]>=18 and q["long"]>=8 and q["within"]>=8
                    if cue=="s" else q["familiar"]>=15)
            rows.append(dict(schedule=key,cue=cue,mode=mode,passed=passed,**q))
    s={(r["schedule"],r["mode"]):r for r in rows if r["cue"]=="s"}
    a,b0=(sum(s[k,m]["familiar"] for k in ("10ms","25ms")) for m in ("physical","base"))
    fixed=s["20ms","base"]
    assert fixed["estimates"]==s["20ms","physical"]["estimates"]
    return dict(rows=rows,proofs=[item["proof"] for item in records.values()],
                learned=len(w)+1,ridge=r,magnitude=float(w.norm()),improvement=(a-b0)/2.,
                passed=bool(a>b0 and all(z["passed"] for z in rows if z["mode"]=="physical"))),w,b
