"""LUGGAGE. Branch each final story state to eight independent enquiries."""
from pathlib import Path
from hashlib import sha256
from time import monotonic
import os
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import luggage_cell as l
from luggage_cell import c
from wicker_run import digest,read,save,weights,capacity,values,mass


def folder(h,i,arm):
    assert arm in c.ARMS and i in (1,2,3)
    return h/f"v2luggage{i}"/arm


def sources():
    return {s:digest(Path(__file__).with_name(s+".py"))for s in
            ("luggage_cell","luggage_cases","luggage_run","portage_cases","violin_cases","wicker_run")}


def setup(i,book,model,deck):
    return dict(seed=i,arm=model.kind,seed_start=i+l.INIT,epoch=c.STEPS,lr=.003,clip=1.,
                config=sources(),lessons=deck,params=l.count(model),history=model.size,
                local=2*l.W+l.H,lexicon=len(book),parent=mass(model),version=str(torch.__version__))


@torch.inference_mode()
def check(net,rows,book):
    x=l.observe(rows,book)
    v=l.run(net,x)
    delta=float((v-l.run(net,x,True)).abs().max())
    y=l.observe([(s,q,a[::-1])for s,q,a in rows],book)
    assert all(torch.equal(u,w)for u,w in zip(x,y,strict=True))
    prefix,state=l.prefix(net,x)
    # These different questions must not affect any stored story contact.
    y=l.observe([(s,["Nothing else."]*len(q),a)for s,q,a in rows],book)
    _,copy=l.prefix(net,y)
    ahead=max(float((a-b).abs().max())for a,b in zip(state,copy,strict=True))
    # Compare a literal concatenation and a single branched read, with
    # real word-by-word accumulation and no story/question delimiter.
    j=2
    joined=[(s+" "+q[j],[""],a)for s,q,a in rows]
    saved=l.run(net,l.observe(joined,book),True)[:,0]
    direct=float((v[:,j]-saved).abs().max())
    assert max(delta,ahead,direct)<.001,(delta,ahead,direct)
    return dict(serial=delta,suffix=ahead,whole=direct,hidden=1)


def update(net,batch,book,opt):
    opt.zero_grad(set_to_none=True)
    logits=l.run(net,l.observe(batch,book))
    expected=l.responses(batch)
    loss=F.cross_entropy(logits.flatten(0,1),expected.flatten())
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    hits=logits.detach().argmax(-1).eq(expected)
    opt.step()
    return [float(loss.detach()),float(norm),int(hits.sum()),int(hits.all(-1).sum())]


def train(h,i,phase,arms):
    book=c.vocabulary(i)
    deck=c.course(i)
    for a in arms:
        capacity(h)
        start=monotonic()
        net=l.make(len(book),i,a)
        cfg=setup(i,book,net,deck)
        d=folder(h,i,a)
        d.mkdir(exist_ok=True,parents=True)
        intro=c.lesson(i,1)
        precheck=check(net,intro,book)
        opt=torch.optim.Adam(net.parameters(),lr=.003,fused=False,foreach=False)
        if phase=="check":
            initial=mass(net)
            trace=update(net,intro,book,opt)
            assert mass(net)!=initial and trace[1]>0
            print("check",i,a,cfg["params"],cfg["history"],precheck,trace,flush=True)
            continue
        proof=dict(plan=cfg,checked=precheck,trace=[])
        if phase=="fit":
            prior=read(d/"pre.json")["proof"]
            assert prior["plan"]==cfg and prior["checked"]==precheck
            assert digest(d/"step100.pt")==prior["checkpoint"]
            state=torch.load(d/"step100.pt",map_location="cpu",weights_only=True)
            assert state["config"]==cfg and state["at"]==100
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["opt"])
            assert mass(net)==prior["anchor"]
            proof["origin"]=digest(d/"pre.json")
        for n in range(1 if phase=="pre"else 101,(110 if phase=="pre"else c.STEPS)+1):
            proof["trace"].append(update(net,c.lesson(i,n),book,opt))
            if n==100:
                proof["anchor"]=mass(net)
                proof["checkpoint"]=weights(d/"step100.pt",
                    dict(config=cfg,net=net.state_dict(),opt=opt.state_dict(),at=100))
            if n==110:
                proof["restart"]=mass(net)
                if phase=="fit":
                    assert prior["restart"]==proof["restart"]and prior["trace"][-10:]==proof["trace"]
            if n%512==0:print(i,a,n,round(proof["trace"][-1][0],4),round(monotonic()-start,1),flush=True)
        if phase=="fit":
            proof["model"]=mass(net)
            proof["weight"]=weights(d/"model.pt",net.state_dict())
        elapsed=monotonic()-start
        save(d/(phase+".json"),dict(proof=proof,elapsed=elapsed))
        print("finished",i,a,phase,round(elapsed,2),flush=True)


def choices(z):
    assert torch.isfinite(z).all()
    pair,idx=z.topk(2,-1)
    gap=pair[:,:,0]-pair[:,:,1]
    won=gap.gt(1e-6)
    return dict(picks=idx[:,:,0].masked_fill(~won,-1).tolist(),ties=int((~won).sum()),
                minimum=float(gap.min()),levels=sha256(values(z)).hexdigest())


@torch.inference_mode()
def examine(net,rows,book,reverse):
    observed=l.observe(rows,book)
    _,_,q=observed
    sensor,state=l.prefix(net,observed)
    copies=tuple(v.clone()for v in state)
    keep=sha256(b"".join(values(v)for v in state)).hexdigest()
    out={}
    def reply(z,method="ordinary"):
        return l.answer(net,sensor,q,z,method)
    main=reply(state)
    assert torch.equal(main,reply(copies))
    out["ordinary"]=choices(main)
    swapped=list(range(7,-1,-1))if reverse else [3,7,0,4,5,1,2,6]
    shuffled=l.answer(net,sensor,q[:,swapped],copies)[:,[swapped.index(k)for k in range(8)]]
    assert (main-shuffled).abs().max()<.001
    assert choices(shuffled)["picks"]==out["ordinary"]["picks"]
    if net.kind!="gru":
        for v in ("zero","repeat"):out[v]=choices(reply(state,v))
    for bit,factor in ((4,"route"),(8,"travel")):
        change=torch.arange(len(rows))^bit
        moved=(*state[:-1],state[-1][change])
        out[factor]=choices(reply(moved))
    mute=torch.zeros_like(q)
    out["noquestion"]=choices(l.answer(net,sensor,mute,state))
    out["absent"]=choices(l.answer(net,sensor,q,net.initial(len(rows))))
    out["neither"]=choices(l.answer(net,sensor,mute,net.initial(len(rows))))
    assert all(torch.equal(u,v)for u,v in zip(state,copies,strict=True))
    return dict(prefix=keep,readings=out,sensor=check(net,rows,book))


def evaluate(h,i,phase,arms):
    book=c.vocabulary(i)
    deck=c.course(i)
    reverse=phase=="replay"
    for a in (arms[::-1]if reverse else arms):
        start=monotonic()
        d=folder(h,i,a)
        result=read(d/"fit.json")["proof"]
        net=l.make(len(book),i,a)
        assert result["plan"]==setup(i,book,net,deck)
        assert result["weight"]==digest(d/"model.pt")
        net.load_state_dict(torch.load(d/"model.pt",map_location="cpu",weights_only=True))
        assert result["model"]==mass(net)
        net.eval()
        trial=dict(seed=i,arm=a,source=digest(d/"fit.json"),model=mass(net),cases={})
        for p in (c.PANELS[::-1]if reverse else c.PANELS):
            data=examine(net,c.held(p),book,reverse)
            trial["cases"][p]=dict(data,**c.information(p,book))
        if reverse:assert read(d/"exam.json")["proof"]==trial
        elapsed=monotonic()-start
        save(d/(phase+".json"),dict(proof=trial,elapsed=elapsed))
        print("verified",i,a,phase,round(elapsed,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    i,phase=int(sys.argv[2]),sys.argv[3]
    arms=tuple(sys.argv[4:])or c.ARMS
    assert i in (1,2,3)and set(arms)<=set(c.ARMS)
    assert phase in ("pre","fit","check","exam","replay")
    (evaluate if phase in ("exam","replay")else train)(h,i,phase,arms)
