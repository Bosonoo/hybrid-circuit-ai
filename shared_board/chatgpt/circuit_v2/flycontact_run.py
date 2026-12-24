"""FLYCONTACT. Compare paired and separated junction currents on actual mixed duration tasks."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flycontact_cases as d
import flycontact_cell as cell
import flysettler_run as parent
from flysettler_run import cost,lib,seal,step

INTERVENTIONS=("separate","shift","sham")
AFFECTED=("mixed","reverse")


def site(h,i,a,r):
    assert i in (1,2,3)and a in cell.FAMILIES and r in cell.ARMS
    return h/f"v2flycontact{i}"/a/r


def code():
    return {**parent.code(),**{"junction_"+k:seal(Path(__file__).with_name("flycontact_"+k+".py").read_bytes())
                                 for k in ("cell","cases","run")}}


def train(root,i,a,r,repeat,proof):
    course='varied'
    m=cell.make(i,a,r)
    p=site(root,i,a,r)
    f=p/"final.pt"
    early=p/"early.pt"
    opt=torch.optim.Adam(m.parameters(),lr=.01,foreach=False)
    if repeat:
        mine=json.loads((p/"fit.json").read_bytes())
        z=mine["proof"]
        assert z["checkpoint"]==seal(early.read_bytes()) and z["weights"]==seal(f.read_bytes())
        v=torch.load(early,map_location="cpu",weights_only=True)
        assert v["begin"]==proof and v["log"]==mine["log"][:100]
        lib.install(m,opt,v)
        with torch.no_grad():
            recover=seal(*m.flow(v["obs"],v["state"]))
        assert recover==z["resume"]
        steps=mine["log"]
        for j in range(101,111):assert step(m,opt,i,j,course)==steps[j-1]
        m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    else:
        assert not early.exists() and not f.exists()
        steps=[]
        for j in range(1,513):
            steps.append(step(m,opt,i,j,course))
            if j==100:
                with torch.no_grad():
                    x,_,_=d.parent.training(i,81479,course)
                    suffix=x[9:].clone()
                    state=m.flow(x[:9])[1][-1].clone()
                    recover=seal(*m.flow(suffix,state))
                with early.open("xb")as out:
                    torch.save(dict(obs=suffix,state=state,log=steps,begin=proof,**lib.state(m,opt)),out)
        with f.open("xb") as out:torch.save(m.state_dict(),out)
    assert lib.digest(m)==steps[-1]["end"]
    assert seal(bytes.fromhex("".join(q["data"] for q in steps)))==proof["course"]
    proof.update(resume=recover,checkpoint=seal(early.read_bytes()),weights=seal(f.read_bytes()))
    return m,steps



@torch.no_grad()
def evaluate(m,n,mode=None):
    x,y,e=d.panel(n)
    begin=time.monotonic()
    l,z=m.flow(x,route=mode)
    interval=time.monotonic()-begin
    assert l.isfinite().all()and z.isfinite().all()
    logits=l[e,torch.arange(x.shape[1])]
    top=logits.topk(2,dim=-1)
    pred=torch.where(top.values[...,0]-top.values[...,1]>1.e-6,top.indices[...,0],-1)
    if n=="rename":
        labels=torch.tensor(d.RENAME+(-1,))
        y=labels[y]
        pred=labels[pred]
        logits=logits[...,torch.tensor(d.RENAME).argsort()]
    good=pred==y
    before=torch.cat((torch.ones_like(good[:1]),good[:-1]))
    first=before.long().cummin(0).values.bool() & ~good
    assert (first.sum(0)==(~good).any(0)).all()
    gained=good&~before
    dropped=before&~good
    ans=parent.ref.d.pulse.score(logits[-1])
    assert ans=="".join("abcdefx"[k] for k in pred[-1].tolist())
    return dict(data=seal(x,y),trace=seal(l,z),steps=len(x),answers=ans,
           loss=float(torch.nn.functional.cross_entropy(logits[-1],y[-1])),
           dynamics=seal(pred),marks=torch.stack([q.sum(1)for q in (good,first,gained,dropped)],1).tolist()),interval


def run(h,i,a,r,stage):
    assert stage in ("fit","repeat")
    p=site(h,i,a,r)
    p.mkdir(exist_ok=True,parents=True)
    out=p/(stage+".json")
    again=stage=="repeat"
    m=cell.make(i,a,r)
    course=seal(bytes.fromhex("".join(seal(x,y)for x,y,_ in (cost.c.training(i,j)for j in range(1,513)))))
    proof=dict(seed=i,arm=a,route=r,n=m.n,width=m.width,code=code(),first=lib.digest(m),
          version=str(torch.__version__),course=course)
    if out.exists():
        v=json.loads(out.read_bytes())["proof"]
        assert all(v[k]==q for k,q in proof.items())
        return
    begin=time.monotonic()
    m,trace=train(h,i,a,r,again,proof)
    m.eval()
    proof.update(last=lib.digest(m),observations={})
    elapsed=time.monotonic()-begin
    times={}
    trials=[(n,None)for n in d.PANELS]
    if r=="together":trials+=[(n,alt)for n in AFFECTED for alt in INTERVENTIONS]
    for n,alt in reversed(trials)if again else trials:
        key=n if alt is None else n+"_"+alt
        val,dt=evaluate(m,n,alt)
        proof["observations"][key]=val
        times[key]=dt
    obs=proof["observations"]
    if r=="together":
        for k in AFFECTED:assert obs[k]==obs[k+"_sham"]
    if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    lib.save(out,dict(proof=proof,log=[]if again else trace,train=elapsed,times=times,total=time.monotonic()-begin))
    print("FLYCONTACT",i,a,r,stage,round(time.monotonic()-begin,1),flush=True)


def check(i):
    assert len(d.plans())==64
    x,y,e=d.parent.training(i,59513,"varied")
    # Matched pre-contact ambiguity. Receiver E is inactive, only the
    # location of the prior unique holding voltage changes.
    v=torch.zeros(2,6)
    v[0,2]=v[1,1]=1.
    g=torch.ones_like(v)
    g[:,[2,4]]=1.5
    assert cell.mingle(v,g,"together")[0]>cell.mingle(v,g,"together")[1]
    assert cell.mingle(v,g,"separate")[0]==cell.mingle(v,g,"separate")[1]
    variants=list(cell.ARMS)
    for family in cell.FAMILIES:
        a=cell.make(i,family,"ordinary")
        out,state=a.flow(x)
        for r in variants:
            m=cell.make(i,family,r)
            l,z=m.flow(x)
            assert torch.equal(out,l)and torch.equal(state,z),(family,r,(out-l).abs().max().item())
            if r!="ordinary":
                opt=torch.optim.Adam(m.parameters(),lr=.01,foreach=False)
                step(m,opt,i,1,"varied")
                assert torch.isfinite(m.link.weight.grad).all()and m.link.weight.grad.abs().max()>0
            with torch.no_grad():
                full,activity=m.flow(x)
                assert (activity>=0).all()and(activity<=1).all()
                y2=x.clone()
                y2[10:]=0.
                assert torch.equal(full[:10],m.flow(y2)[0][:10])
                assert torch.equal(m.flow(x[10:],activity[9])[0],full[10:])
                if r!="shift":
                    u=x.clone()
                    perm=torch.tensor(d.RENAME)
                    for b in (0,6):u[...,b:b+6]=x[...,b+perm]
                    assert torch.allclose(m.flow(u)[0],full[...,perm],atol=3e-5,rtol=1e-5)
    for k in d.PANELS:
        x,y,e=d.panel(k)
        assert x.shape[2]==16 and y.shape==e.shape
        assert x[e,torch.arange(x.shape[1]),15].eq(1.).all()
        assert y.shape[-1]==(1536 if k in d.OLD else 768)
    print("FLYCONTACT",i,"identity before learning, split, label, causality, ambiguity and timing checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    if sys.argv[3:]==["check"]:check(i)
    else:run(h,i,*sys.argv[3:])
