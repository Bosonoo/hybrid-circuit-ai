"""One unassisted reply path. All changes to earlier state are examiner-only."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import sys
from time import monotonic
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rushes_train as t
from rushes_train import c,ref,fit,w,data,folder
from rattan_exam import r
import rushes_cases as scenes
from paced_text import Pace


def source(h,i,arm,dev):
    live,book,extra,meta=ref.source(h,i,"cpu",dev,"linked","full")
    parent=meta["net"]
    output=folder(h,i,"linked")/"check.json"
    receipt=w.read(output)["proof"]
    assert receipt["parent"]==parent and receipt["spec"]["scripts"]==t.scripts()
    assert receipt["spec"]["original"]==meta["projection"]
    learned=c.create(i,arm)
    path=folder(h,i,arm)
    fitted=None
    if arm!="linked":
        pilot=w.read(path/"pre.json")["proof"]
        fit0=w.read(path/"fit.json")["proof"]
        assert pilot["plan"]==fit0["plan"]and pilot["trace"][100:]==fit0["trace"][:10]
        assert pilot["restart"]==fit0["restart"]and fit0["origin"]==w.digest(path/"pre.json")
        assert all(fit0["plan"][k]==v for k,v in receipt["spec"].items())
        assert fit0["plan"]["checked"]==w.digest(output)
        assert fit0["plan"]["entry"]==w.flat(learned)
        w.load_flat(path/"extra.f32",learned,learned.count,fit0["trained"])
        fitted=w.digest(path/"fit.json")
    net=c.Writer(live,learned.to(dev)).eval().requires_grad_(False)
    meta.update(parent=parent,net=w.flat(net),change=w.flat(learned),family=arm,
                extra=learned.count,all=sum(z.numel()for z in net.parameters()),
                training=fitted,checker=w.digest(output),run=w.digest(Path(__file__)),
                worlds=w.digest(Path(scenes.__file__)))
    return net,book,extra,meta


class Clock(r.Clock):
    def __init__(self,net,dev,thermal):
        self.thermal=thermal
        super().__init__(net,dev)

    def one(self):
        if self.thermal is not None:self.thermal.poll()
        return super().one()


def record(path,item):
    if path.exists():assert w.read(path)==item
    else:w.write(path,item)
    return w.digest(path)


def pending(target,prev,draws,reverse):
    # Entire visit state after its own arithmetic reply, before the owner
    # asks to continue. No text from that later request in this file.
    if not target.exists():
        assert not reverse
        with target.open("xb")as stream:
            np.savez(stream,prev=prev.cpu().numpy(),draws=draws.cpu().numpy())
    with np.load(target,allow_pickle=False)as saved:
        copied=torch.from_numpy(saved["prev"]).to(prev.device)
        q=torch.from_numpy(saved["draws"])
    assert torch.equal(prev,copied)and torch.equal(draws,q)
    return copied,q,dict(file=w.digest(target),before=r.freeze(prev),draws=r.freeze(q))


def unassisted(clock,mask,messages):
    state=None
    rec={}
    for n,label in enumerate(("first","second","aside")):
        rec[label],state=r.answer(clock,mask,[z[n]for z in messages],state)
    assert rec["aside"]["end"]==r.freeze(state)
    return rec,state


def histories(clock,mask,draws,card,phase,g,samples,site,proof,order):
    fresh=card=="fresh"
    cases,count=scenes.rows(card,g)
    play=draws[:,[j for j,_ in cases]]
    frames={}
    for k in order(range(4)):
        msgs=[samples[card,k,j,d]for j,d in cases]
        rec,state=unassisted(clock,mask,msgs)
        rec.update(n=count,before=r.freeze(state),values=r.freeze(state[:,:c.D]))
        frames[k]=(rec,state,[z[-1]for z in msgs])
    for k in order(range(4)):
        rec,past,lines=frames[k]
        ordinary=past.clone()
        opp=frames[k^1][1]
        assert past.shape==opp.shape
        rec["switched"]=r.freeze(opp[:,:c.D])
        rec["suffix"]={}
        for op in order(("natural",)if fresh else scenes.MODES):
            base=past.clone()
            questions=lines
            noise=play
            if op=="transfer":
                base[:,:c.D]=opp[:,:c.D]
            elif op=="blank":
                base[:,:c.D]=0.
            elif op=="phrasing":
                questions=[samples["phrasing",k,j,d][-1]for j,d in cases]
            elif op=="natural"and not fresh and k==0 and g==0:
                base,noise,before=pending(site/"pending.npz",past,play,phase=="replay")
                proof["restart"]=before
            assert torch.equal(base[:,c.D:],ordinary[:,c.D:])
            result,end=r.answer(clock,mask,questions,base,noise)
            assert result["end"]==r.freeze(end)
            assert torch.equal(past,ordinary)
            rec["suffix"][op]=dict(before=r.freeze(base),opening=w.stamp(questions),story=result)
        if not fresh:
            z=rec["suffix"]
            assert z["natural"]==z["sham"]
            if k==g==0:proof["restart"]["suffix"]=w.stamp(z["natural"])
            if proof["family"]in ("linked","now"):
                for op in ("blank","transfer"):assert z[op]["story"]==z["natural"]["story"]
        name=f"{card}_{k}_{g}.json"
        proof["items"][name]=record(site/name,rec)


@torch.no_grad()
def run(h,i,arm,dev,phase):
    data.check(h)
    assert phase in ("check","exam","replay")and dev in ("cpu","cuda")
    start=monotonic()
    hot=None
    if dev=="cuda":
        hot=Pace()
        hot.poll(True)
    net,book,extra,proof=source(h,i,arm,dev)
    samples=scenes.deck(h,extra)
    clock=Clock(net,dev,hot)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    draws=torch.tensor(book["noise"],dtype=torch.float64)
    assert draws.shape==(192,24)
    site=folder(h,i,arm)/dev
    site.mkdir(exist_ok=True)
    proof.update(deck=w.stamp(list(samples.values())),columns=clock.buf.size(1),
                 clock=clock.proof,items={})
    reverse=phase=="replay"
    def order(x):return list(reversed(x))if reverse else x
    if phase=="check":
        # Short technical check on a practice question. No held reply is scored.
        _,directory,_,_=ref.pack.package.paths(h,i)
        cfg=w.read(data.location(h,i,"cpu")/"collect.json")["proof"]["config"]
        x,_,_=data.course(directory,cfg)
        trial=x[0,:12,:72].tolist()
        _,a=clock.advance(trial)
        _,b=clock.advance(trial)
        assert torch.equal(a,b)
        print("check",i,arm,dev,clock.ticks,proof["all"],proof["columns"],flush=True)
        return
    begin=monotonic()
    for kind,g in order([("standard",j)for j in range(3)]+[("fresh",0)]):
        data.free(h)
        histories(clock,mask,draws,kind,phase,g,samples,site,proof,order)
        print(i,arm,phase,kind,g,clock.ticks,round(monotonic()-begin,2),flush=True)
    for j,index in enumerate(order(scenes.FAMILY)):
        data.free(h)
        if index[0]=="retained":rec=r.one(clock,mask,book,extra,draws,index)
        else:
            form,d,g=index
            panel=(book if form=="common"else extra)[form][d]
            def select(key):return panel[key][12*g:12*(g+1)]
            _,state=clock.advance(select("context"))
            rec=dict(initial=r.freeze(state))
            for key in order(("story","job","tool","effect")):
                noise=draws[:,12*g:12*(g+1)]if key=="story"else None
                rec[key],_=r.answer(clock,mask,select(key),state,noise)
                assert r.freeze(state)==rec["initial"]
        name=r.name(index)
        proof["items"][name]=record(site/name,rec)
        if j%6==0:print(i,arm,phase,j,clock.ticks,round(monotonic()-begin,2),flush=True)
    proof["ticks"]=clock.ticks
    assert len(proof["items"])==34
    assert proof["net"]==w.flat(net) and proof["parent"]==w.flat(net.parent)
    if reverse:assert w.read(site/"exam.json")["proof"]==proof
    setup=begin-start
    duration=monotonic()-begin
    fit.write(site/(phase+".json"),dict(proof=proof,setup=setup,seconds=duration,
              pause=hot.wait if hot else 0.,peak=hot.high if hot else 0))
    print("verified",i,arm,phase,clock.ticks,round(duration,2),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
