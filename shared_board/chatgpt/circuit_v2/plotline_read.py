"""PLOTLINE. Emit a draft and keep its live state through four new calls.

The only external input after the writer begins is its own output and later
user messages. No read from the completed document, task tag or forced word.
"""
from pathlib import Path
import sys
import os
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_read as reader
import plotline_train as fit
from plotline_train import w,cell
from seafold_read import freeze,N,WIDTH,answer,Clock

STATES=("original",*cell.ARMS)
DIRECT=tuple((f,d,0)for f in ("common","far")for d in range(4))
PANELS=DIRECT+(("retained",0,0),("retained",0,1),("open",0,0))

def name(index):
    return "%s_%d_%d.json"%index


def policy(base,p,info,device,arm):
    branch="linked"if arm=="original"else arm
    model,weights=fit.build(base,p,info,branch,device,False)
    if arm!="original":
        out=p/("author_"+arm)
        trial=w.read(out/"fit.json")
        prefix=w.read(out/"pre.json")
        assert trial["witness"]==prefix["witness"] and trial["method"]==prefix["method"]
        assert trial["updates"][:10]==prefix["updates"][-10:]
        method=trial["method"]
        assert method["files"]==fit.files() and method["input"]==w.digest(p/"deck.json")
        assert method["parent"]==info["weights"] and method["arm"]==arm
        assert method["contact"]["contacts"]==w.digest(p/"contacts.json")
        assert method["contact"]["field"]==w.flat(model.field)
        w.load_flat(out/"active.f32",weights,method["params"],trial["trained"])
        assert method["immutable"]==w.flat(model,weights)
    return model.requires_grad_(False).eval()


def free(clock,mask,lines,state,rand,sampled=N):
    prob,state=clock.advance(lines,state)
    start=freeze(state)
    ids=[]
    bads=[]
    alive=torch.ones(N,dtype=torch.bool)
    for j in range(len(rand)):
        if not alive.any():
            break
        p=prob.masked_fill(~mask,-torch.inf)
        cdf=(p.double()/.8).softmax(-1).cumsum(-1)
        chosen=(cdf<=rand[j,:,None]).long().sum(-1)
        chosen[sampled:]=p[sampled:].argmax(-1)
        assert torch.isfinite(prob).all() and mask[chosen].all()
        ids.append(torch.where(alive,chosen,-1))
        bads.append(alive&~mask[prob.argmax(-1)])
        clock.x[:,0].copy_(chosen)
        nxt=clock.one()
        following=nxt[:,WIDTH:]
        state=torch.where(alive[:,None].to(following.device),following,state)
        clock.buf.copy_(state)
        prob=nxt[:,:WIDTH].cpu().clone()
        clock.ticks+=1
        alive=alive & chosen.ne(3)
    return dict(start=start,end=freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(bads,1).sum(1).tolist()),state


def one(clock,mask,book,extra,rolls,index):
    family,d,g=index
    if family=="retained":
        return {str(k):answer(clock,mask,z[g*N:(g+1)*N],None)[0]for k,z in enumerate(book["retained"])}
    if family=="open":
        return dict(open=free(clock,mask,extra[family],None,rolls[1],6)[0])
    draft,live=free(clock,mask,extra[family][d],None,rolls[0])
    record=dict(story=draft)
    # First ask a question with a different purpose. Do not reset.
    for k,n in ((1,"math"),(0,"name"),(2,"keep"),(3,"edit")):
        record[n],live=answer(clock,mask,extra["later"][k],live)
    return record


@torch.no_grad()
def run(base,p,device,arm,phase):
    assert sys.flags.isolated and not sys.flags.optimize
    assert phase in ("probe","exam","replay") and arm in STATES
    assert device=="cpu"and phase=="probe" or device=="cuda"and sys.platform=="linux"
    start=time.monotonic()
    w.disk(p)
    info,_=fit.source(base,p,device)
    model=policy(base,p,info,device,arm)
    clock=Clock(model,device)
    book=w.read(base/"queries.json")
    extra=w.read(p/"branches.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    rolls=[torch.tensor(extra[k],dtype=torch.float64)for k in ("draft","wide")]
    assert [list(d.size())for d in rolls]==[[768,N],[2048,N]]and len(mask)==WIDTH and mask[3]
    out=p/("author_"+arm)
    attest=dict(seed=info["seed"],arm=arm,source=w.digest(p/"deck.json"),inputs=w.digest(base/"queries.json"),
         state=clock.layout,net=w.flat(model),checks=clock.proof,contacts=w.digest(p/"contacts.json"),field=w.flat(model.field),files=fit.files(),reader=w.digest(Path(__file__)),
         records={})
    attest["state"]=[list(v)for v in clock.layout]
    if phase=="probe":
        # Real early recurrence, retained question and branch. No held stories scored here.
        first=book["retained"][0][:12]
        q,s=clock.advance(first)
        assert torch.isfinite(q).all()
        s0=s.clone()
        a,_=answer(clock,mask,[[3,2]]*N,s,rolls[0][:4,:12])
        b,_=answer(clock,mask,[[3,2]]*N,s0,rolls[0][:4,:12])
        assert a==b
        print("reader test",s.shape[1],clock.ticks,freeze(s),flush=True)
        return
    out.mkdir(exist_ok=True)
    rev=phase=="replay"
    ready=time.monotonic()
    for k,index in enumerate(reversed(PANELS)if rev else PANELS):
        trial=one(clock,mask,book,extra,rolls,index)
        key=name(index)
        row=out/key
        if rev:
            assert w.read(row)==trial
            attest["records"][key]=w.digest(row)
        else:attest["records"][key]=w.write(row,trial)
        if k%4==0:print(arm,phase,k,clock.ticks,round(time.monotonic()-ready,2),flush=True)
    attest["ticks"]=clock.ticks
    if rev:assert w.read(out/"exam.json")["proof"]==attest
    w.write(out/(phase+".json"),dict(proof=attest,ready=ready-start,seconds=time.monotonic()-start))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3],sys.argv[4],sys.argv[5])
