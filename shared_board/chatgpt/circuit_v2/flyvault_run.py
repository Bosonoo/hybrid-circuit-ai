"""FLYVAULT. Restore mid-event and match the first ten resumed training steps."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvault_cases as d
import flyvault_cell as cell
import flyonset_run as ancestor
import flysettler_run as parent
from flysettler_run import cost,lib,seal

INTERVENTIONS=cell.ALTS
AFFECTED=tuple(n for n in d.NEW if n.startswith("far"))


def site(h,i,a,r):
    assert i in (1,2,3)and a in cell.FAMILIES and r in cell.ARMS
    return h/f"v2flyvault{i}"/a/r


def code():
    return {**ancestor.scripts(),**{"vault_"+k:seal(Path(__file__).with_name("flyvault_"+k+".py").read_bytes())
                                 for k in ("cell","cases","run")}}


def step(m,opt,i,j,course):
    opt.zero_grad(set_to_none=True)
    base,y,eq=cost.c.training(i,j)
    if course=="original":x,e=base,torch.tensor(eq)[:,None].expand(-1,len(y[0]))
    else:
        x,test,e=parent.d.training(i,j,course)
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
    course='varied'
    m=cell.Relay(i,a,r)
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
                    x,_,_=parent.d.training(i,81479,course)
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
def evaluate(m,n,mode=None):
    x,y,e=d.panel(n)
    t=time.monotonic()
    if mode=="sham":
        perm=torch.tensor(d.REORDER)
        u=x.clone()
        for j in (0,6):u[...,j:j+6]=x[...,j+perm]
        l,z=m.flow(u)
        l=l[...,perm.argsort()]
    else:l,z=m.flow(x,route=mode)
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
    m=cell.Relay(i,a,r)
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
    if r=="store_pair":trials+=[(n,alt)for n in AFFECTED for alt in INTERVENTIONS]
    for n,alt in reversed(trials)if again else trials:
        key=n if alt is None else n+"_"+alt
        val,dt=evaluate(m,n,alt)
        proof["observations"][key]=val
        times[key]=dt
    obs=proof["observations"]
    assert obs["merged"]["answers"]==obs["single"]["answers"]
    assert obs["merged"]["trace"]==obs["single"]["trace"]
    proof["gates"]=m.weight.detach().tolist()
    if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    lib.save(out,dict(proof=proof,log=[]if again else trace,train=elapsed,times=times,total=time.monotonic()-begin))
    print("FLYVAULT",i,a,r,stage,round(time.monotonic()-begin,1),flush=True)


def check(i):
    x,y,end=parent.d.training(i,59513,"varied")
    for family in cell.FAMILIES:
        base=cost.make(family,i)
        for label in cell.ARMS:
            m=cell.Relay(i,family,label)
            with torch.no_grad():
                out,state=m.flow(x)
                assert torch.equal(out[6:],m.flow(x[6:],state[5])[0])
                if label.startswith("live"):
                    assert torch.equal(out,base.flow(x)[0])
                else:
                    assert torch.equal(out[0],out[1])and torch.equal(out[4],out[5])
                change=x.clone()
                change[8:]=0.
                assert torch.equal(m.flow(change)[0][:8],out[:8])
            opt=torch.optim.Adam(m.parameters(),lr=.01,foreach=False)
            step(m,opt,i,1,"varied")
            assert torch.isfinite(m.weight.grad).all()
            assert bool(m.weight.grad[1]!=0)==(not label.endswith("plain"))
            del m,opt
    for n in d.NEW:
        x,y,end=d.panel(n)
        assert x.shape[-1]==16 and len(x[0])==576 and end.shape==y.shape
        assert len(end)in (13,97)and torch.all(x[end,torch.arange(576),15]==1)
    print("FLYVAULT",i,"baseline and hold, causality, gradients, late labels and boundaries verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    if sys.argv[3:]==["check"]:check(i)
    else:run(h,i,*sys.argv[3:])
