"""FLYSETTLER. Preregistered duration variation. Original circuits and loss."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flysettler_cases as d
import flysettle_run as ref
from flysettle_run import lib,seal,cost

ARMS=("slots","tied")
COURSES=("original","fixed","varied")


def site(root,i,a,course):
    assert a in ARMS and i in (1,2,3) and course in COURSES
    return root/("v2flysettler"+str(i))/a/course


def code():
    return {**ref.code(),**{"cadence_"+k:seal(Path(__file__).with_name("flysettler_"+k+".py").read_bytes())
                            for k in ("cases","run")}}


def parent(h,i,a):
    path=ref.site(h,i,a,"match")
    u,v=[json.loads((path/(k+".json")).read_bytes())["proof"]for k in ("fit","repeat")]
    assert u==v and u["code"]==ref.code() and (u["seed"],u["arm"],u["objective"])==(i,a,"match")
    file=path/"final.pt"
    assert seal(file.read_bytes())==u["weights"]
    m=cost.make(a,i)
    m.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    assert lib.digest(m)==u["last"]
    return m,u


def step(m,opt,i,j,course):
    opt.zero_grad(set_to_none=True)
    base,y,eq=cost.c.training(i,j)
    if course=="original":x,e=base,torch.tensor(eq)[:,None].expand(-1,len(y[0]))
    else:
        x,test,e=d.training(i,j,course)
        assert torch.equal(test,y)
    idx=torch.arange(len(y[0]))
    out,state=m.flow(x)
    l=out[e,idx]
    loss=torch.nn.functional.cross_entropy(l.flatten(0,1),y.flatten())
    aux,used=cost.alignment(state[e,idx],l,y,'match')
    total=loss+2*aux
    assert torch.isfinite(total)
    total.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(loss.detach()),norm=float(grad),data=seal(base,y),shown=seal(x,y,e),state=seal(out,state),
                right=int((l.argmax(-1)==y).sum()),end=lib.digest(m),align=float(aux.detach()),used=used)


def train(root,i,a,course,repeat,proof):
    m=cost.make(a,i)
    p=site(root,i,a,course)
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
                    x,_,_=d.training(i,81479,course)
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
def evaluate(m,n):
    x,y,e=d.panel(n)
    begin=time.monotonic()
    l,z=m.flow(x)
    interval=time.monotonic()-begin
    assert l.isfinite().all()and z.isfinite().all()
    logits=l[e,torch.arange(x.shape[1])]
    top=logits.topk(2,dim=-1)
    pred=torch.where(top.values[...,0]-top.values[...,1]>1.e-6,top.indices[...,0],-1)
    good=pred==y
    before=torch.cat((torch.ones_like(good[:1]),good[:-1]))
    first=before.long().cummin(0).values.bool() & ~good
    assert (first.sum(0)==(~good).any(0)).all()
    gained=good&~before
    dropped=before&~good
    ans=ref.d.pulse.score(l[-1])
    assert ans=="".join("abcdefx"[k] for k in pred[-1].tolist())
    return dict(data=seal(x,y),trace=seal(l,z),steps=len(x),answers=ans,
           loss=float(torch.nn.functional.cross_entropy(logits[-1],y[-1])),
           dynamics=seal(pred),marks=torch.stack([q.sum(1)for q in (good,first,gained,dropped)],1).tolist()),interval


def run(h,i,a,course,stage):
    assert stage in ("fit","repeat")
    p=site(h,i,a,course)
    p.mkdir(parents=True,exist_ok=True)
    out=p/(stage+".json")
    again=stage=="repeat"
    model,source=parent(h,i,a)
    m=cost.make(a,i)
    assert source["first"]==lib.digest(m)
    proof=dict(seed=i,arm=a,objective=course,n=m.n,width=m.width,code=code(),first=lib.digest(m),source=source["last"],
               version=str(torch.__version__),course=source["course"])
    if out.exists():
        v=json.loads(out.read_bytes())["proof"]
        assert all(v[k]==q for k,q in proof.items())
        return
    begin=time.monotonic()
    if course=="original":
        m=model
        trace=[]
        proof.update({k:source[k]for k in ("checkpoint","resume","weights")})
    else:m,trace=train(h,i,a,course,again,proof)
    m.eval()
    proof.update(last=lib.digest(m),observations={})
    duration=time.monotonic()-begin
    times={}
    for n in reversed(d.PANELS)if again else d.PANELS:
        v,seconds=evaluate(m,n)
        proof["observations"][n]=v
        times[n]=seconds
        if course=="original" and n in d.EARLIER:assert v==source["observations"][n]
    if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    lib.save(out,dict(proof=proof,log=[]if again else trace,train=duration,times=times,total=time.monotonic()-begin))
    print("FLYSETTLER",i,a,course,stage,round(time.monotonic()-begin,1),flush=True)


def check(i):
    assert d.verify()==256
    for a in ARMS:
        u=cost.make(a,i)
        v=cost.make(a,i)
        opt=torch.optim.Adam(u.parameters(),lr=.01,foreach=False)
        control=torch.optim.Adam(v.parameters(),lr=.01,foreach=False)
        z=step(u,opt,i,1,"original")
        w=cost.step(v,control,i,1,"match")
        assert w.items()<=z.items()
        for k in ("fixed","varied"):
            x,y,e=d.training(i,319,k)
            with torch.no_grad():
                logits,state=u.flow(x)
                b=x.clone()
                b[11:]=0.
                assert torch.equal(logits[:11],u.flow(b)[0][:11])
                assert torch.equal(u.flow(x[10:],state[9])[0],logits[10:])
                assert torch.equal(x[e,torch.arange(x.shape[1]),15],torch.ones_like(y))
    print("FLYSETTLER",i,"verified 256 endings and old update, streams and masks")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    seed=int(sys.argv[2])
    assert seed in (1,2,3)
    if sys.argv[3:]==["check"]:check(seed)
    else:
        assert len(sys.argv)==5
        a,stage=sys.argv[3:]
        for k in reversed(COURSES)if stage=="repeat"else COURSES:run(home,seed,a,k,stage)
