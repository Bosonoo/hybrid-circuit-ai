"""FLYSETTLE. Reuse sealed control fits and train only the declared objectives."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flysettle_cost as cost
import flysettle_cases as d
import flyfold_run as fold
from flyfold_run import lib,seal,old


def site(root,i,a,course):
    assert i in (1,2,3)and a in cost.FAMILIES+cost.PLAIN and course in cost.COURSES
    return root/("v2flysettle"+str(i))/a/course


def code():
    return {**fold.codes(),"reserved":seal(Path(__file__).with_name("flymap_cases.py").read_bytes()),
            **{"settle_"+n:seal(Path(__file__).with_name("flysettle_"+n+".py").read_bytes())
               for n in ("cost","cases","run")}}


def parent(h,i,a):
    if a in ("hybrid","tied"):
        p=fold.site(h,i)/a
        b,c=[json.loads((p/(k+".json")).read_bytes())["proof"]for k in ("fit","repeat")]
        assert b==c and b["code"]==fold.codes() and b["arm"]==a and b["seed"]==i
        assert b["weights"]==seal((p/"final.pt").read_bytes())
        m=cost.make(a,i)
        assert lib.digest(m)==b["first"]
        m.load_state_dict(torch.load(p/"final.pt",map_location="cpu",weights_only=True))
        assert lib.digest(m)==b["last"]
        return m,b
    m,b=d.pulse.parent(h,i,a)
    return m,dict(first=b["first"],last=b["endpoint"],weights=b["last"],checkpoint=b["middle"],
                  resume=b["resumed"],course=b["course"])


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
        for j in range(101,111):assert cost.step(m,opt,i,j,course)==steps[j-1]
        m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    else:
        assert not early.exists() and not f.exists()
        steps=[]
        for j in range(1,513):
            steps.append(cost.step(m,opt,i,j,course))
            if j==100:
                with torch.no_grad():
                    x,_,_=old.c.training(i,81479)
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
    logits=l[e]
    top=logits.topk(2,dim=-1)
    pred=torch.where(top.values[...,0]-top.values[...,1]>1.e-6,top.indices[...,0],-1)
    good=pred==y
    before=torch.cat((torch.ones_like(good[:1]),good[:-1]))
    first=before.long().cummin(0).values.bool() & ~good
    assert (first.sum(0)==(~good).any(0)).all()
    gained=good&~before
    dropped=before&~good
    ans=d.pulse.score(l[-1])
    assert ans=="".join("abcdefx"[k] for k in pred[-1].tolist())
    return dict(data=seal(x,y),trace=seal(l,z),steps=len(x),answers=ans,
           loss=float(torch.nn.functional.cross_entropy(logits[-1],y[-1])),
           dynamics=seal(pred),marks=torch.stack([q.sum(1)for q in (good,first,gained,dropped)],1).tolist()),interval


def run(h,i,a,course,stage):
    assert stage in ("fit","repeat") and (a not in cost.PLAIN or course=="original")
    p=site(h,i,a,course)
    p.mkdir(parents=True,exist_ok=True)
    out=p/(stage+".json")
    again=stage=="repeat"
    ref,source=parent(h,i,a)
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
        m=ref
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
        if course=="original":
            if a in ("hybrid","tied")and n in source["panels"]:
                oldtest=source["panels"][n]
                assert v["trace"]==oldtest["trace"]and v["answers"]==oldtest["answers"]
            if a in d.pulse.ARMS and n in d.pulse.PANELS:
                earlier=d.pulse.path(h,i,a)/"replay.json"
                assert v["trace"]==json.loads(earlier.read_bytes())["proof"]["trials"][n]["trace"]
    if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    lib.save(out,dict(proof=proof,log=[]if again else trace,train=duration,times=times,total=time.monotonic()-begin))
    print("FLYSETTLE",i,a,course,stage,round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    if sys.argv[3:]==["check"]:
        assert i in (1,2,3)
        cost.verify(i)
        assert d.verify()==256
        for a in ("local","slots","gru5","gru49"):
            m,p=parent(h,i,a)
            assert lib.digest(cost.make(a,i))==p["first"]
        print("FLYSETTLE held 256, detached anchors, baseline update and future isolation",i)
    else:
        assert len(sys.argv)==5
        a,stage=sys.argv[3:]
        objectives=cost.COURSES if a in cost.FAMILIES else ("original",)
        for objective in reversed(objectives)if stage=="repeat"else objectives:
            run(h,i,a,objective,stage)
