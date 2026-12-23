"""Frozen replay of the directional reader, with a three-contact decision."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordmark_run as old
import wordmarkr_cases as decks
from wordmarkr_cell import Late
from wicker_run import read,weights,inputs,mass,digest,response,save,capacity
from wickerr_totals import encode


def where(h,i):return h/f"v2wordmarkr{i}"


def code():
    return {k:digest(Path(__file__).with_name(k+".py"))for k in
            ("wordmarkr_run","wordmarkr_cell","wordmarkr_cases","wordmark_run","wordmark_cell","wordmark_cases")}


def frozen(h,i,name):
    assert name in ("next","gru")
    home=old.where(h,i,name)
    same=read(home/"replay.json")["proof"]
    assert same==read(home/"exam.json")["proof"]
    fit=read(home/"fit.json")["proof"]
    assert fit["weight"]==digest(home/"model.pt")
    model,_,config=old.start(h,i,name)
    assert same["config"]==config==fit["setup"]["config"]
    model.load_state_dict(torch.load(home/"model.pt",map_location="cpu",weights_only=True),strict=True)
    assert mass(model)==fit["trained"]==same["model"]
    return model.eval(),same


def combined(raw,seq,ids):
    seqs=[inputs(raw,seq[j])[:2]for j in ids]
    limit=max(x.size(1)for x,_ in seqs)
    return torch.cat([F.pad(x,(0,0,0,limit-x.size(1)))for x,_ in seqs]),torch.cat([n for _,n in seqs])


def code16(z):
    d=encode(response(z))
    return d["choices"]+d["ties"]


def grade(model,mode,x,n,opposite=None):
    t0=monotonic()
    observed=model.stream(x,n)
    delay=monotonic()-t0
    if mode=="gru":
        predicted=model(x,n)
    else:
        bank,q,stored=model.compute(x,n)
        predicted=model.read(bank,q)
    difference=float((predicted-observed).abs().max())
    assert difference<.001
    got=[code16(z)for z in observed.split(16)]
    assert got==[code16(z)for z in predicted.split(16)]
    resp=[dict(output=value,drift=difference)for value in got]
    if opposite is not None and mode!="gru":
        in2,l2=opposite
        order=torch.arange(len(n))^8
        assert torch.equal(l2[order],n)and torch.equal(in2[order,:,-1],x[:,:,-1])
        _,_,g=model.compute(in2[order],n)
        sham=model.read(*model.compute(x,n,stored.clone())[:2])
        assert torch.equal(sham,predicted)
        moved,q2,_=model.compute(x,n,g)
        assert torch.equal(q,q2)
        swap=model.read(moved,q2)
        assert torch.equal(swap[:,12:],predicted[:,12:])
        for r,alt,block in zip(resp,swap.split(16),(stored-g).split(16),strict=True):
            r.update(exchange=code16(alt),change=float(block.abs().max()))
    return resp,delay


def readiness(x,n):
    # Public check of causal boundaries using random weights on practice only.
    for m in decks.ARMS[:-1]:
        model=Late(m).eval()
        model.gain.weight.normal_(0,.25)
        model.gain.bias.normal_(0,.1)
        out,_=grade(model,m,x,n)
        assert len(out)==1
        alt=x.clone()
        alt[:,6:,:-1]=torch.flip(alt[:,6:,:-1],(0,))
        y=model.compute(x,n)[2]
        altered=model.compute(alt,n)[2]
        assert torch.equal(y[:,:3],altered[:,:3])
        y=model.compute(x,n)[2]
        z=model.initial(len(x))
        saved=None
        for j in range(8):
            z=model.step(z,x[:,j],(j<n[:,None]).float())
            if j==4:saved=tuple(t.clone()for t in z)
        altstate=saved
        for j in range(5,8):
            altstate=model.step(altstate,x[:,j],(j<n[:,None]).float())
        assert all(torch.equal(a,b)for a,b in zip(z,altstate,strict=True))
        assert model.state_count()==1397 and sum(t.numel()for t in model.parameters())==15945
        print("check",m,len(out),out[0]["drift"],flush=True)


@torch.inference_mode()
def main(h,i,phase):
    torch.manual_seed(i)
    if phase=="check":
        raw,seq,_=old.data([next(iter(decks.c.teaching(i)))])
        readiness(*inputs(raw,seq[0])[:2])
        return
    base,prior=frozen(h,i,"next")
    gru,control=frozen(h,i,"gru")
    root=where(h,i)
    root.mkdir(parents=True,exist_ok=True)
    cases=decks.decks()
    panels={k:old.data(z)for k,z in cases.items()}
    proof=dict(seed=i,code=code(),torch_version=str(torch.__version__),
               original=mass(base),other=mass(gru),
               panels={k:v[2]["deck"]for k,v in panels.items()},results={})
    order=lambda seq:list(reversed(seq))if phase=="replay"else seq
    timings={}
    for mode in order(decks.ARMS):
        capacity(h)
        start=monotonic()
        model=gru if mode=="gru"else Late(mode).eval()
        if mode!="gru":
            model.load_state_dict(base.state_dict(),strict=True)
            assert mass(model)==mass(base)and model.state_count()==base.state_count()
        records=proof["results"][mode]={}
        runtime=0.
        for p in order(decks.ALL):
            rows=records[p]={}
            for k in order(range(0,24,4)):
                ids=list(range(k,k+4))
                x,n=combined(*panels[p][:2],ids)
                alt=combined(*panels[decks.OTHER[p]][:2],ids)if p in decks.OTHER and mode!="gru"else None
                out,cost=grade(model,mode,x,n,alt)
                runtime+=cost
                for j,record in zip(ids,out,strict=True):
                    if p in decks.c.ALL and mode in ("first","gru"):
                        ref=control if mode=="gru"else prior
                        sample=encode(ref["records"][p][str(j)]["reads"]["ordinary"])
                        assert record["output"]==sample["choices"]+sample["ties"],(mode,p,j)
                    rows[str(j)]=record
        assert mass(model)==proof["other"if mode=="gru"else"original"]
        timings[mode]=dict(all_seconds=monotonic()-start,stream_seconds=runtime)
        print("verified",phase,i,mode,timings[mode],flush=True)
    if phase=="replay":assert proof==read(root/"exam.json")["proof"]
    save(root/(phase+".json"),dict(proof=proof,timings=timings))


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    assert sys.flags.isolated and not sys.flags.optimize
    home=Path(sys.argv[1]).resolve()
    assert home==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    seed=int(sys.argv[2])
    part=sys.argv[3]
    assert seed in (1,2,3)and part in ("check","exam","replay")
    main(home,seed,part)
