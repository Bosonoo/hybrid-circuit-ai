"""WORDMARK • fit only after the three primary paired replays qualify."""
from collections import defaultdict
from pathlib import Path
from time import monotonic
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordmark_cases as c
from wordmark_cell import Shift,Delay
import twoends_run as before
import twoends_scores as earlier
from caesura_run import data
from wicker_run import weights,capacity,save,digest,read,inputs,update,choices,response,mass,guard


def where(h,i,arm):return h/f"v2wordmark{i}"/arm


def qualify(h):
    assert earlier.ROOT==h
    details=[]
    for i in (1,2,3):
        d=defaultdict(list)
        earlier.study(d,i)
        passive,=[x for x in d["changes"]if x["panel"]=="passive"]
        opposite=d["decision"][0]["transfers"]
        details.append([i,passive["gain"],opposite,c.stamp(d["records"])])
    assert all(up>=40 and pairs<48 for _,up,pairs,_ in details),details
    return details


def settings():
    return {s:digest(Path(__file__).with_name(s+".py"))for s in
        ("wordmark_cell","wordmark_cases","wordmark_run","twoendsr_cases","twoendsr_cell","twoends_run","twoends_cell","twoends_cases")}


def start(h,i,arm):
    assert arm in c.ARMS+c.BASE
    base=arm if arm in c.BASE or arm=="gru"else "both"
    reference,info,receipt=before.load(h,i,base)
    model=reference
    if arm not in c.BASE and arm!="gru":
        model=Shift(arm)if arm=="turn"else Delay(arm)
        missed,extra=model.load_state_dict(reference.state_dict(),strict=False)
        assert not extra and missed==["gain.weight","gain.bias"]
        assert all((k.startswith("gain."))==v.requires_grad for k,v in model.named_parameters())
        assert model.state_count()==reference.state_count()
    return model,reference,dict(seed=i,arm=arm,original=info["model"],replayed=receipt,
         start=mass(model),state=model.state_count(),params=sum(p.numel()for p in model.parameters()),
         trainable=sum(p.numel()for p in model.parameters()if p.requires_grad)if arm not in c.BASE else 0,
         steps=c.STEPS,rate=.003,teacher=3,version=str(torch.__version__),scripts=settings())


def train(h,i,phase):
    approval=qualify(h)
    raw,seq,course=data(c.teaching(i))
    assert len(seq)==c.STEPS
    for arm in c.ARMS:
        capacity(h)
        timer=monotonic()
        model,ref,cfg=start(h,i,arm)
        measure=guard(model,inputs(raw,seq[0]))
        assert measure["matched"]
        if arm!="gru":
            assert cfg["trainable"]==386
            with torch.no_grad():
                x,n,y=inputs(raw,seq[0])
                assert torch.equal(model(x,n),ref(x,n))
                assert torch.equal(model(x,n)[:,12:],ref(x,n)[:,12:])
        path=where(h,i,arm)
        path.mkdir(parents=True,exist_ok=True)
        setup=dict(config=cfg,training=course,checked=measure,passage=approval)
        opt=torch.optim.Adam([v for v in model.parameters()if v.requires_grad],lr=.003,fused=False,foreach=False)
        if phase=="check":
            z=update(model,inputs(raw,seq[0]),opt)
            assert z[1]>0 and mass(model)!=cfg["start"]
            print("checked",i,arm,measure,z[1],flush=True)
            continue
        initial=phase=="pre"
        trace=[]
        obj=dict(setup=setup)
        if not initial:
            pre=read(path/"pre.json")["proof"]
            assert pre["setup"]==setup and digest(path/"point100.pt")==pre["checkpoint"]
            trial=torch.load(path/"point100.pt",map_location="cpu",weights_only=True)
            assert trial["setup"]==setup
            model.load_state_dict(trial["net"],strict=True)
            opt.load_state_dict(trial["opt"])
            assert mass(model)==pre["anchor"]
        for step in range(0 if initial else 100,110 if initial else c.STEPS):
            trace.append(update(model,inputs(raw,seq[step]),opt))
            if step==99:
                obj["anchor"]=mass(model)
                obj["checkpoint"]=weights(path/"point100.pt",dict(net=model.state_dict(),opt=opt.state_dict(),setup=setup))
            if step==109:
                obj["restart"]=mass(model)
                if not initial:assert obj["restart"]==pre["restart"]and trace==pre["trace"][100:]
        if not initial:
            obj.update(trained=mass(model),origin=digest(path/"pre.json"),weight=weights(path/"model.pt",model.state_dict()))
            assert obj["trained"]!=cfg["start"]
            if arm!="gru":
                assert all(torch.equal(model.state_dict()[k],v)for k,v in ref.state_dict().items())
        obj["trace"]=trace
        elapsed=monotonic()-timer
        save(path/(phase+".json"),dict(proof=obj,elapsed=elapsed))
        print(i,arm,phase,trace[-1][0],round(elapsed,2),flush=True)


def panels():
    deck={p:list(c.held(p))for p in c.ALL}
    for a,b in c.TRANSFER.items():
        for x,y in zip(deck[a],deck[b],strict=True):c.check_pair(x,y)
    return {p:data(deck[p])for p in deck}


@torch.inference_mode()
def examine(h,i,phase):
    scenes=panels()
    order=lambda s:list(reversed(s))if phase=="replay"else s
    other={**c.TRANSFER,**{v:k for k,v in c.TRANSFER.items()}}
    for arm in order(c.ARMS+c.BASE):
        timer=monotonic()
        model,ref,cfg=start(h,i,arm)
        path=where(h,i,arm)
        path.mkdir(parents=True,exist_ok=True)
        meta={}
        if arm in c.ARMS:
            stage=read(path/"fit.json")["proof"]
            assert cfg==stage["setup"]["config"] and digest(path/"model.pt")==stage["weight"]
            model.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True),strict=True)
            assert mass(model)==stage["trained"]
            meta["fit"]=digest(path/"fit.json")
        else:
            earlier_path=h/f"v2twoends{i}"/arm
            baseline=read(earlier_path/"replay.json")["proof"]
            assert baseline==read(earlier_path/"exam.json")["proof"]
            meta["fit"]=digest(earlier_path/"replay.json")
        model.eval()
        repeat=arm in ("turn","gru")
        if repeat:
            restored=read(h/f"v2twoendsr{i}"/arm/"replay.json")["proof"]
            assert mass(model)==restored["model"]
        entries={}
        extra={}
        for panel in order(c.ALL):
            raw,seq,held=scenes[panel]
            entries[panel]={}
            if panel in other and isinstance(model,Shift):extra[panel]={}
            for j in order(range(24)):
                x,n,_=inputs(raw,seq[j])
                out=choices(model,x,n)
                if arm in c.BASE and panel in c.old.ALL:
                    assert out==baseline["records"][panel][str(j)]
                if repeat and panel in c.earlier.ALL:
                    assert out==restored["records"][panel][str(j)]
                entries[panel][str(j)]=out
                if panel in other and isinstance(model,Shift):
                    alternate,cases,_=scenes[other[panel]]
                    twin,lengths,_=inputs(alternate,cases[j])
                    match=torch.arange(16)^8
                    assert torch.equal(n,lengths[match])
                    assert torch.equal(twin[match,:,-1],x[:,:,-1])
                    m,q,r=model.compute(x,n)
                    _,_,g=model.compute(twin[match],n)
                    a,b,_=model.compute(x,n,r.clone())
                    sham=response(model.read(a,b))
                    assert sham==out["reads"]["ordinary"]
                    v,w,_=model.compute(x,n,g)
                    assert torch.equal(q,w)
                    exchange=response(model.read(v,w))
                    assert [k[1:]for k in exchange["answer"]]==[k[1:]for k in sham["answer"]]
                    extra[panel][str(j)]=dict(choice=exchange,identity=c.stamp(sham),gain=float((g-r).abs().max()))
        record=dict(config=cfg,model=mass(model),records=entries,exchanged=extra,held={p:v[2]for p,v in scenes.items()},**meta)
        if phase=="replay":assert record==read(path/"exam.json")["proof"]
        elapsed=monotonic()-timer
        save(path/(phase+".json"),dict(proof=record,elapsed=elapsed))
        print("verified",i,arm,phase,round(elapsed,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed=int(sys.argv[2])
    phase=sys.argv[3]
    assert seed in (1,2,3)and phase in ("check","pre","fit","exam","replay")
    (examine if phase in ("exam","replay")else train)(h,seed,phase)
