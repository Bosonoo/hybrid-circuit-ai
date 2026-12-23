"""CAESURA. Identical practice, same live evidence, different effect of a full stop."""
from pathlib import Path
from time import monotonic
import sys
import os
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cases as c
import caesura_cell as cell
import wickerr_run as prior
from wicker_run import (mass,digest,save,read,weights,capacity,guard,update,choices,
                         inputs,STEPS,LR)
from wickerr_run import base


def configure(i,net,arm):
    s=base.configure(i,net)
    s.update(treatment=arm,wording=c.COURSE,auxiliary=c.old.AUX+i,
        revision={n:digest(Path(__file__).with_name("wickerr_"+n+".py"))for n in ("cases","cell","run")},
        boundary={n:digest(Path(__file__).with_name("caesura_"+n+".py"))for n in ("cases","cell","run")})
    return s


def data(batch):
    table,packed,info=c.prepare(batch)
    return torch.from_numpy(table),[tuple(torch.from_numpy(y)for y in q)for q in packed],info


def path_for(h,i,arm):return h/f"v2caesura{i}"/arm


def train(h,i,phase,arms):
    t0=monotonic()
    raw,series,stats=data(c.deck(i))
    assert len(series)==STEPS
    print(i,phase,stats["sequences"],stats["contacts"],round(monotonic()-t0,2),flush=True)
    for arm in arms:
        capacity(h)
        net=cell.make(i,arm)
        settings=configure(i,net,arm)
        ref="pooled"if arm=="pooled"else ("gru"if arm=="gru"else "window")
        prev=prior.path_for(h,i,c.COURSE,ref)
        earlier=read(prev/"pre.json")["proof"]
        assert stats==dict(earlier["training"],marks=stats["marks"])
        if arm!="gru":assert mass(net)==earlier["settings"]["start"]
        x,n,y=inputs(raw,series[0])
        other=cell.earlier.make(i,ref)
        zero=x.clone()
        zero[:,:,-1]=0.
        delta=(net(zero,n)-other(x[:,:,:-1],n)).abs().max().item()
        assert delta<.0001
        witness=guard(net,(x,n,y))
        witness["prior"]=delta
        assert witness["matched"]
        if phase=="check":
            print(i,arm,settings["params"],settings["state"],witness,flush=True)
            continue
        proof=dict(settings=settings,training=stats,guard=witness)
        path=path_for(h,i,arm)
        path.mkdir(exist_ok=True,parents=True)
        opt=torch.optim.Adam(net.parameters(),lr=LR,foreach=False,fused=False)
        start=monotonic()
        before=phase=="pre"
        file=path/("point100.pt"if before else "model.pt")
        if not before:
            saved=path/"point100.pt"
            pre=read(path/"pre.json")["proof"]
            assert digest(saved)==pre["checkpoint"]
            assert all(pre[k]==v for k,v in proof.items())
            obj=torch.load(saved,map_location="cpu",weights_only=True)
            assert obj["setup"]==proof
            net.load_state_dict(obj["net"],strict=True)
            opt.load_state_dict(obj["optim"])
            assert mass(net)==pre["anchor"]
        trace=[]
        for j in range(0 if before else 100,110 if before else STEPS):
            trace.append(update(net,inputs(raw,series[j]),opt))
            if j==99:
                anchor=mass(net)
                ck=weights(file,dict(net=net.state_dict(),optim=opt.state_dict(),setup=dict(proof)))
                proof.update(anchor=anchor,checkpoint=ck)
            if j==109:
                current=mass(net)
                if not before:
                    assert trace[:10]==pre["trace"][100:] and current==pre["restart"]
                proof["restart"]=current
        if not before:
            proof.update(trained=mass(net),origin=digest(path/"pre.json"),weight=weights(file,net.state_dict()))
            assert proof["trained"]!=settings["start"]
        proof["trace"]=trace
        dt=monotonic()-start
        save(path/(phase+".json"),dict(proof=proof,elapsed=dt))
        print(i,arm,phase,trace[-1][0],trace[-1][2:],round(dt,2),flush=True)


def examine(h,i,phase,arms):
    panels={f:data(c.held(f))for f in c.TESTS}
    reverse=phase=="replay"
    order=lambda v:list(reversed(v))if reverse else v
    for arm in order(arms):
        start=monotonic()
        path=path_for(h,i,arm)
        kind=arm.removeprefix("original_")
        reused=kind!=arm
        old=prior.path_for(h,i,c.COURSE,kind)if reused else path
        net=cell.earlier.make(i,kind)if reused else cell.make(i,arm)
        entry=read(old/"fit.json")["proof"]
        s=configure(i,net,arm)
        assert entry["settings"]==(prior.configure(i,net,kind,c.COURSE)if reused else s)
        assert digest(old/"model.pt")==entry["weight"]
        net.load_state_dict(torch.load(old/"model.pt",map_location="cpu",weights_only=True),strict=True)
        net.eval()
        assert mass(net)==entry["trained"]
        out=dict(config=s,model=mass(net),trained=digest(old/"fit.json"),held={},records={})
        ref=None
        if old!=path:
            ref=read(old/"replay.json")["proof"]
            assert ref==read(old/"exam.json")["proof"]
        for f in order(c.TESTS):
            raw,series,meta=panels[f]
            out["held"][f]=meta
            out["records"][f]={}
            for j in order(range(24)):
                x,n,_=inputs(raw,series[j])
                got=choices(net,x[:,:,:-1].contiguous()if reused else x,n)
                if ref is not None and f in ref["records"]:assert ref["records"][f][str(j)]==got
                out["records"][f][str(j)]=got
        assert mass(net)==out["model"]
        if reverse:assert out==read(path/"exam.json")["proof"]
        dt=monotonic()-start
        path.mkdir(exist_ok=True,parents=True)
        save(path/(phase+".json"),dict(proof=out,elapsed=dt))
        print(i,arm,phase,len(out["records"]),round(dt,2),flush=True)


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path(sys.argv[1]).resolve()
    assert root==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    seed=int(sys.argv[2])
    phase=sys.argv[3]
    assert seed in (1,2,3)and phase in ("check","pre","fit","exam","replay")
    evaluating=phase in ("exam","replay")
    choices=list(c.ARMS)
    if evaluating:choices+=["original_"+a for a in c.BASE]
    selected=sys.argv[4:]or choices
    assert len(set(selected))==len(selected) and set(selected)<=set(choices)
    (examine if evaluating else train)(root,seed,phase,selected)


if __name__=="__main__":main()
