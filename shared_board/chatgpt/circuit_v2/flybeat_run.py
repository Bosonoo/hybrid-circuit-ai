"""FLYBEAT. Frozen duration forks. Read weights only after checking archived proofs."""
from pathlib import Path
import json,sys,time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flycontact_run as newer
from flycontact_run import cell,cost,lib,seal,parent

KINDS=("match","fixed")+cell.ARMS
WIDTHS=tuple(range(1,9))


def code():
    return {**newer.code(),"beat":seal(Path(__file__).read_bytes())}


def origin(h,i,a,r):
    assert r in KINDS and a in cell.FAMILIES and i in (1,2,3)
    builder=dict(match=parent.ref,fixed=parent).get(r,newer)
    return builder.site(h,i,a,r),builder


def site(h,i,a,r):return h/f"v2flybeat{i}"/a/r


def load(h,i,a,r):
    path,src=origin(h,i,a,r)
    proof,repeat=[json.loads((path/(n+".json")).read_bytes())["proof"]for n in ("fit","repeat")]
    assert proof==repeat and proof["code"]==src.code()
    assert (proof["seed"],proof["arm"],proof.get("route",proof.get("objective")))==(i,a,r)
    assert seal((path/"final.pt").read_bytes())==proof["weights"]
    m=cell.make(i,a,r if src==newer else "ordinary")
    m.load_state_dict(torch.load(path/"final.pt",map_location="cpu",weights_only=True))
    m.eval()
    assert lib.digest(m)==proof["last"]
    key="short"if src==newer else"transfer"
    rec=src.evaluate(m,key)[0]
    assert rec==proof["observations"][key]
    return m,proof,path


def trial(m,path,rev):
    orders=[(a,j)for a in range(30)for j in range(6)]
    if rev:orders.reverse()
    x,y,e=cost.c.streams([j for a,j in orders],[(a,)for a,j in orders])
    index=torch.arange(180).flip(0)if rev else torch.arange(180)
    assert e==[3,7]
    begin,states=m.flow(x[:4])
    opening=begin[-1,index].topk(2,dim=-1)
    margin=opening.values[:,0]-opening.values[:,1]
    right=int(((margin>1.e-6)&opening.indices[:,0].eq(y[0,index])).sum())
    saved=states[-1][index].clone()
    assert torch.equal(saved,saved[:6].repeat(30,1))
    if rev or path.is_file():
        v=np.load(path,allow_pickle=False)
        assert torch.equal(saved[:6],torch.from_numpy(v))
        start=torch.from_numpy(v).repeat(30,1)[index]
    else:
        with path.open("xb")as fp:np.save(fp,saved[:6].numpy(),allow_pickle=False)
        start=states[-1]
    steady=x[4:5].expand(8,-1,-1).contiguous()
    dark=x[7:8].expand(9,-1,-1).contiguous()
    l,s=m.flow(steady,start)
    out={}
    digest={}
    for n in (reversed(WIDTHS)if rev else WIDTHS):
        u,v=m.flow(dark,s[n-1])
        signals=torch.cat((l[n-1:n],u))[:,index]
        track=torch.cat((s[n-1:n],v))[:,index]
        given=torch.cat((x[:4],steady[:n],dark))
        whole,walk=m.flow(given)
        assert torch.equal(whole[3+n:][:,index],signals)
        assert torch.equal(walk[3+n:][:,index],track)
        if n==3:assert torch.equal(whole[:8],m.flow(x)[0])
        pred=signals.topk(2,dim=-1)
        best=pred.indices[...,0].clone()
        best[(pred.values[...,0]-pred.values[...,1])<=1.e-6]=-1
        truth=y[1,index].view(1,-1,1).expand(len(signals),-1,-1)
        alt=signals.scatter(2,truth,-torch.inf).max(2).values
        gap=signals.gather(2,truth).squeeze(-1)-alt
        assert torch.equal(gap.gt(1.e-6),best==truth.squeeze(-1))
        mark=gap.mul(1.e6).round().int()
        out[str(n)]=dict(choices=["".join("abcdefx"[j] for j in t)for t in best.tolist()],
                        margin=[mark[q].tolist()for q in (0,1,9)])
        digest[str(n)]=seal(given[:,index],track,signals)
    return dict(recognised=right,saved=seal(saved),inputs=seal(x[:,index],y[:,index]),traces=digest,rows=out)


@torch.no_grad()
def run(h,i,a,r,stage):
    assert stage in ("exam","replay")
    rev=stage=="replay"
    start=time.monotonic()
    m,v,prev=load(h,i,a,r)
    target=site(h,i,a,r)
    target.mkdir(parents=True,exist_ok=True)
    file=target/"initial.npy"
    observed=trial(m,file,rev)
    end=target/(stage+".json")
    proof=dict(seed=i,arm=a,route=r,model=v["last"],code=code(),source=seal((prev/"repeat.json").read_bytes()),
          opening=seal(file.read_bytes()),**observed)
    if rev:assert proof==json.loads((target/"exam.json").read_bytes())["proof"]
    if end.exists():assert proof==json.loads(end.read_bytes())["proof"]
    else:lib.save(end,dict(proof=proof,seconds=time.monotonic()-start))
    print("FLYBEAT",i,a,r,stage,flush=True)


if __name__=="__main__":
    assert not sys.flags.optimize and sys.flags.isolated
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    a=sys.argv[3]
    if sys.argv[4]=="ready":
        for r in KINDS:
            if not (origin(h,i,a,r)[0]/"repeat.json").is_file():continue
            t=site(h,i,a,r)
            if sys.argv[5]=="replay"and not(t/"exam.json").is_file():continue
            if (t/"replay.json").exists():continue
            run(h,i,a,r,sys.argv[5])
    else:run(h,i,a,*sys.argv[4:])
