"""FLYVAULTR. Practice intensity at matched times. Parent parity required."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvaultr_cases as d
import flyvault_run as ref
from flyvault_run import cell,cost,lib,seal


def site(h,i,a,r):
    assert i in (1,2,3)and a in cell.FAMILIES and r in d.MODES
    return h/f"v2flyvaultr{i}"/a/r


def code():
    return {**ref.code(),**{"adjust_"+s:seal(Path(__file__).with_name("flyvaultr_"+s+".py").read_bytes())
                               for s in ("cases","run")}}


def step(m,opt,i,j,course):
    opt.zero_grad(set_to_none=True)
    base,y,eq=cost.c.training(i,j)
    x,test,e=d.practice(i,j,course)
    assert torch.equal(test,y)
    idx=torch.arange(len(y[0]))
    out,state=m.flow(x)
    l=out[e,idx]
    loss=torch.nn.functional.cross_entropy(l.flatten(0,1),y.flatten())
    aux,used=cost.alignment(state[e,idx,:7],l,y,'match')
    total=loss+2*aux
    assert torch.isfinite(total)
    total.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(loss.detach()),norm=float(grad),data=seal(base,y),shown=seal(x,y,e),state=seal(out,state),
                right=int((l.argmax(-1)==y).sum()),end=lib.digest(m),align=float(aux.detach()),used=used)


def train(root,i,a,r,repeat,proof):
    course=r
    m=cell.Relay(i,a,"store_pair")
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
                    x,_,_=d.practice(i,81479,course)
                    suffix=x[6:].clone()
                    state=m.flow(x[:6])[1][-1].clone()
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
    t=time.monotonic()
    l,z=m.flow(x)
    dt=time.monotonic()-t
    assert z.isfinite().all()and z.min()>=0 and z.max()<=1 and l.isfinite().all()
    logits=l[e,torch.arange(len(y[0]))]
    v=logits.topk(2,dim=-1)
    pred=torch.where(v.values[...,0]-v.values[...,1]>1.e-6,v.indices[...,0],-1)
    good=pred==y
    before=torch.cat((torch.ones_like(good[:1]),good[:-1]))
    first=before.long().cummin(0).values.bool() & ~good
    assert (first.sum(0)==(~good).any(0)).all()
    return dict(data=seal(x,y,e),trace=seal(l,z),steps=len(x),
        answers="".join("abcdefx"[k]for k in pred[-1].tolist()),
        loss=float(torch.nn.functional.cross_entropy(logits[-1],y[-1])),
        dynamics=seal(pred),perfect="u"+"".join("01"[k]for k in good.all(0).long().tolist()),
        marks=torch.stack([q.sum(1)for q in (good,first,good&~before,before&~good)],1).tolist()),dt


def run(h,i,a,r,stage):
    assert stage in ("fit","repeat")
    p=site(h,i,a,r)
    p.mkdir(exist_ok=True,parents=True)
    out=p/(stage+".json")
    again=stage=="repeat"
    m=cell.Relay(i,a,'store_pair')
    course=seal(bytes.fromhex("".join(seal(x,y)for x,y,_ in (cost.c.training(i,j)for j in range(1,513)))))
    z=ref.site(h,i,a,'store_pair')
    q=json.loads((z/"repeat.json").read_bytes())["proof"]
    original=json.loads((z/"fit.json").read_bytes())
    assert q==original["proof"]and q["code"]==ref.code()and q["course"]==course
    assert q["first"]==lib.digest(m)and q["weights"]==seal((z/"final.pt").read_bytes())
    proof=dict(seed=i,arm=a,course_name=r,source=seal((z/"repeat.json").read_bytes()),n=m.n,width=m.width,code=code(),first=lib.digest(m),
          version=str(torch.__version__),course=course)
    if out.exists():
        v=json.loads(out.read_bytes())["proof"]
        assert all(v[k]==q for k,q in proof.items())
        return
    begin=time.monotonic()
    if r=="parent":
        m.load_state_dict(torch.load(z/"final.pt",map_location="cpu",weights_only=True))
        trace=[]
        assert lib.digest(m)==q["last"]
    else:
        m,trace=train(h,i,a,r,again,proof)
        assert [v["data"]for v in trace]==[v["data"]for v in original["log"]]
    assert lib.digest(m)==q["last"]or r!="parent"
    m.eval()
    proof.update(last=lib.digest(m),observations={})
    elapsed=time.monotonic()-begin
    times={}
    for key in reversed(d.PANELS)if again else d.PANELS:
        val,dt=evaluate(m,key)
        if r=="parent"and key in d.old.PANELS:assert val==q["observations"][key]
        proof["observations"][key]=val
        times[key]=dt
    obs=proof["observations"]
    assert obs["merged"]["answers"]==obs["single"]["answers"]
    assert obs["merged"]["trace"]==obs["single"]["trace"]
    proof["gates"]=m.weight.detach().tolist()
    if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    lib.save(out,dict(proof=proof,log=[]if again else trace,train=elapsed,times=times,total=time.monotonic()-begin))
    print("FLYVAULTR",i,a,r,stage,round(time.monotonic()-begin,1),flush=True)


def check(i):
    d.verify()
    x,y,e=d.practice(i,411,"parent")
    u,p,q=d.practice(i,411,"early")
    v,f,g=d.practice(i,411,"late")
    assert torch.equal(y,p)and torch.equal(y,f)and torch.equal(e,q)and torch.equal(e,g)
    assert (x!=u).any()and torch.equal(u.sort(0).values,v.sort(0).values)
    assert torch.equal((x-u).roll(1,0),x-v)
    for a in cell.FAMILIES:
        original,early,late=(cell.Relay(i,a,"store_pair")for _ in range(3))
        out,state=original.flow(x)
        altered=x.clone()
        altered[7:]=0
        assert torch.equal(original.flow(altered)[0][:7],out[:7])
        assert torch.equal(original.flow(x[7:],state[6])[0],out[7:])
        idx=torch.arange(len(y[0]))
        assert torch.equal(early.flow(u)[0][e,idx],out[e,idx])
        seen=[]
        for m,r in zip((original,early,late),d.MODES):
            m.train()
            opt=torch.optim.Adam(m.parameters(),lr=.01,foreach=False)
            seen.append(step(m,opt,i,411,r))
            assert m.weight.grad.isfinite().all()and m.weight.grad[1]!=0
        assert len({s["shown"]for s in seen})==3 and len({s["data"]for s in seen})==1
        assert seen[0]["end"]==seen[1]["end"]!=seen[2]["end"]
    print("FLYVAULTR",i,"causality, positions, activity, gradients, hold, early control")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    if sys.argv[3:]==["check"]:check(i)
    else:run(h,i,*sys.argv[3:])
