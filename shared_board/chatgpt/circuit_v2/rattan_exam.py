"""Frozen RATTAN. Full stories, examiner-only swaps and a process restart."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from time import monotonic
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_train as t
from rattan_train import c,pack,fit
from whetstone_collect import cell,author,check,location,free,files,w,examiner as r


class Intervention(nn.Module):
    """Replace only the added 64 values at readout, under examiner control."""
    def __init__(self,live):
        super().__init__()
        self.live=live

    def initial(self,n):
        state=self.live.initial(n)
        return ((state[0][0].new_zeros(n,c.LINKS),),)+state

    def forward(self,tok,saved):
        raw,tail=self.live.stage(tok,saved[1:])
        z=self.live.read(raw,tok,tail,donor=saved[0][0])
        return z[:,None],(saved[0],)+tail


def source(h,i,learn,dev,arm,mode):
    assert learn=="cpu"and mode in ("tiny","full")and arm in c.ARMS
    net,parent,lesson,policy=author(h,i,dev)
    size=location(h,i,learn)/("collect.json"if mode=="full"else "smoke.json")
    proof=w.read(size)["proof"]
    cfg=proof["config"]
    assert cfg["code"]==files()and cfg["author"]==policy["author"]and cfg["seed"]==i
    assert cfg["device"]==learn
    link=cell.make(i,torch.tensor(proof["columns"]),dev)
    assert w.flat(link)==proof["audit"]["initial"]
    home=pack.home(h,i)
    base=t.identity(home,i,learn,arm,mode)
    done=w.read(base/"fit.json")["proof"]
    pre=w.read(base/"pre.json")["proof"]
    spec=pre["spec"]
    assert done["pre"]==w.digest(base/"pre.json")and spec==done["spec"]and spec["mode"]==mode
    assert spec["seed"]==i and spec["arm"]==arm and spec["source"]==w.digest(Path(t.__file__))
    assert spec["parent"]==w.digest(Path(fit.__file__))and spec["sensor"]==w.digest(home/(mode+".json"))
    assert pre["witness"]==done["updates"][0] and done["updates"][-1]["mass"]==done["trained"]
    assert spec["collect"]==w.digest(size) and spec["author"]==cfg["author"]
    assert spec["params"]==link.params and spec["init"]==w.flat(link)
    w.load_flat(base/"extra.f32",link,link.params,done["trained"])
    region,tag=c.load(h,i,arm)
    assert spec["region"]==tag["region"]and spec["fields"]==tag["fields"]
    ear=c.Contact(region,c.constants(c.alphabet(h))).to(dev)
    live=c.Writer(net,ear,link).requires_grad_(False).eval()
    meta=dict(seed=i,arm=arm,reader=w.digest(Path(__file__)),device=dev,learn=learn,mode=mode,
        fit=w.digest(base/"fit.json"),collect=w.digest(size),author=cfg["author"],projection=w.flat(link),
        net=w.flat(live),params=link.params,fields=tag["fields"],region=tag["region"],constants=ear.table.numel(),
        earlier=w.digest(lesson/"branches.json"),trials=w.digest(parent/"queries.json"))
    return live,w.read(parent/"queries.json"),w.read(lesson/"branches.json"),meta


def receive(clock,mask,book,extra,rolls,index,pair):
    form,d,g=index
    if form not in ("common","novel","far"):return r.one(clock,mask,book,extra,rolls,index)
    def rows(x):return x[12*g:12*(g+1)]
    deck=(extra if form=="far"else book)[form]
    here=deck[d]
    _,context=clock.advance(rows(here["context"]))
    before=r.freeze(context)
    draws=rolls[:,12*g:12*(g+1)]
    line=rows(here["story"])
    story,end,p,meta=r.issue(clock,mask,line,context,draws)
    out=dict(story=story,account=before,**meta)
    for label in ("job","tool","effect"):
        out[label],_=r.answer(clock,mask,rows(here[label]),context)
    assert r.freeze(context)==before
    if form!="far":
        out["instant"],_=r.answer(clock,mask,[here["name"]]*12,end)
        out["aside"],changed=r.answer(clock,mask,[here["aside"]]*12,end)
        out["delayed"],_=r.answer(clock,mask,[here["name"]]*12,changed)
    if pair is not None:
        for name,delta in (("sham",0),("owner",2),("transfer",1)):
            twin=deck[d^delta]
            assert rows(twin["story"])==line
            if delta:
                _,other=clock.advance(rows(twin["context"]))
                _,alt=clock.advance([x[:-1]for x in line],other)
                out[name+"_donor"]=r.freeze(alt)
            else:alt=p
            _,arrived=clock.advance([[2]]*12,alt)
            given=arrived[:,c.SIZE-c.LINKS:c.SIZE]
            assert given.shape==(12,64)
            state=torch.cat((given,p),1)
            out[name],_=r.answer(pair,mask,[[2]]*12,state,draws)
            out[name+"_current"]=r.freeze(given)
        for attr in ("ids","bad"):assert out["sham"][attr]==story[attr]
        assert out["sham"]["start"]!=story["start"]   # includes the extra examiner record
    return out


def outdir(h,i,learn,dev,arm,mode):
    return pack.home(h,i)/(mode+"_"+dev+"_"+arm)


def pending(clock,book,mask,dice,report,reverse):
    # Save at the boundary of an actual response. Reissue the entire suffix
    # from disk on a separate invocation with the same draws and coefficients.
    target=report/"pending.npz"
    here=book["common"][0]
    _,a=clock.advance(here["context"][:12])
    _,b=clock.advance([z[:-1]for z in here["story"][:12]],a)
    if not target.exists():
        assert not reverse
        with target.open("xb")as f:np.savez(f,starting=b.cpu().numpy(),draws=dice[:,:12].numpy())
    with np.load(target,allow_pickle=False)as raw:
        bank=torch.from_numpy(raw["starting"]).to(b.device)
        det=torch.from_numpy(raw["draws"])
    assert torch.equal(b,bank)and torch.equal(det,dice[:,:12])
    recorded,end=r.answer(clock,mask,[[2]]*12,bank,det)
    assert r.freeze(end)==recorded["end"]
    return dict(archive=w.digest(target),before=r.freeze(bank),record=w.stamp(recorded),after=recorded["end"])


@torch.no_grad()
def run(h,i,learn,dev,arm,mode,phase):
    check(h)
    assert phase in ("check","exam","replay")
    t0=monotonic()
    net,book,extra,proof=source(h,i,learn,dev,arm,mode)
    clock=r.Clock(net,dev)
    active=arm=="linked"
    pair=r.Clock(Intervention(net),dev)if active else None
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    dice=torch.tensor(book["noise"],dtype=torch.float64)
    assert dice.shape==(192,24)
    report=outdir(h,i,learn,dev,arm,mode)
    report.mkdir(exist_ok=True)
    proof.update(columns=clock.buf.size(1),clock=clock.proof,parallel=pair.proof if active else None,items={})
    if phase=="check":
        # Four generated positions and one case. No score here.
        small=book["common"][0]
        _,u=clock.advance(small["context"][:12])
        _,q=clock.advance([x[:-1]for x in small["story"][:12]],u)
        result,_=r.answer(clock,mask,[[2]]*12,q,dice[:4,:12])
        if active:
            _,u2=clock.advance([[2]]*12,q)
            other,_=r.answer(pair,mask,[[2]]*12,torch.cat((u2[:,c.SIZE-c.LINKS:c.SIZE],q),1),dice[:4,:12])
            assert all(other[v]==result[v]for v in ("ids","bad"))
        print("check",i,arm,proof["columns"],clock.ticks,flush=True)
        return
    assert mode=="full"
    reverse=phase=="replay"
    start=monotonic()
    proof["resume"]=pending(clock,book,mask,dice,report,reverse)
    for n,index in enumerate(reversed(r.PANELS)if reverse else r.PANELS):
        free(h)
        rec=receive(clock,mask,book,extra,dice,index,pair)
        if tuple(index)==("common",0,0):
            assert w.stamp(rec["story"])==proof["resume"]["record"]
        name=r.name(index)
        f=report/name
        if reverse or f.exists():assert w.read(f)==rec
        else:w.write(f,rec)
        proof["items"][name]=w.digest(f)
        if n%6==0:print(phase,i,arm,n,clock.ticks,round(monotonic()-start,2),flush=True)
    assert w.flat(net)==proof["net"] and w.flat(net.writer)==proof["author"]
    proof["ticks"]=clock.ticks
    proof["twins"]=pair.ticks if active else 0
    if reverse:assert w.read(report/"exam.json")["proof"]==proof
    t.write(report/(phase+".json"),dict(proof=proof,setup=start-t0,seconds=monotonic()-start,
              peak=torch.cuda.max_memory_allocated()if dev=="cuda"else 0))
    print("accepted",i,arm,phase,len(proof["items"]),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
