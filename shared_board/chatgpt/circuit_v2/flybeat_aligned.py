"""FLYBEAT. Preserve unpadded exams. Exact-replay fixture with twelve duplicate rows."""
from pathlib import Path
import json,sys,time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybeat_run as prior
from flybeat_run import KINDS,WIDTHS,newer,cell,cost,lib,seal,parent,origin,load


def code():
    return {**prior.code(),"aligned":seal(Path(__file__).read_bytes())}


def site(h,i,a,r):return h/f"v2flybeata{i}"/a/r


def first(h,i,a,r,m,observed):
    if (i,a)!=(1,"slots"):return {}
    p=prior.site(h,i,a,r)
    original=json.loads((p/"exam.json").read_bytes())["proof"]
    assert original["code"]==prior.code() and lib.digest(m)==original["model"]
    fresh=prior.trial(m,p/"initial.npy",False)
    assert fresh.items()<=original.items()
    back=prior.trial(m,p/"initial.npy",True)
    changed=sum(back["traces"][k]!=fresh["traces"][k]for k in fresh["traces"])
    def margin(replay):
        return max(int(np.abs(np.array(v["margin"])-np.array(replay["rows"][k]["margin"])).max())
                 for k,v in fresh["rows"].items())
    for k,v in fresh["rows"].items():
        assert v["choices"]==observed["rows"][k]["choices"]==back["rows"][k]["choices"]
    return dict(first=seal((p/"exam.json").read_bytes()),changed=changed,
                earlier=margin(back),padded=margin(observed))


def trial(m,path,rev):
    orders=[(a,j)for a in range(30)for j in range(6)]
    orders+=orders[:12]
    if rev:orders.reverse()
    x,y,e=cost.c.streams([j for a,j in orders],[(a,)for a,j in orders])
    index=torch.arange(192).flip(0)if rev else torch.arange(192)
    assert e==[3,7]
    begin,states=m.flow(x[:4])
    opening=begin[-1,index].topk(2,dim=-1)
    margin=opening.values[:,0]-opening.values[:,1]
    right=int(((margin>1.e-6)&opening.indices[:,0].eq(y[0,index]))[:180].sum())
    saved=states[-1][index].clone()
    assert torch.equal(saved,saved[:6].repeat(32,1))
    if rev or path.is_file():
        v=np.load(path,allow_pickle=False)
        assert torch.equal(saved[:6],torch.from_numpy(v))
        start=torch.from_numpy(v).repeat(32,1)[index]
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
        out[str(n)]=dict(choices=["".join("abcdefx"[j] for j in t[:180])for t in best.tolist()],
                        margin=[mark[q,:180].tolist()for q in (0,1,9)])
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
          opening=seal(file.read_bytes()),fixture=first(h,i,a,r,m,observed),**observed)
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
