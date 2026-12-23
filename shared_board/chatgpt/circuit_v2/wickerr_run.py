"""WICKERR. Compare the new window with changing only the time at which evidence arrives."""
from time import monotonic
from pathlib import Path
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickerr_cases as c
import wickerr_cell as cell
import wicker_run as base
from wicker_run import (mass,digest,save,read,weights,capacity,guard,update,choices,
                         data,inputs,STEPS,LR)


def configure(i,net,arm,course):
    s=base.configure(i,net)
    s.update(treatment=arm,wording=course,auxiliary=c.AUX+i,
            revision={n:digest(Path(__file__).with_name("wickerr_"+n+".py"))for n in ("cases","cell","run")})
    return s


def path_for(h,i,course,arm):
    return h/f"v2wickerr{i}"/(course+"_"+arm)


def previous(h,i,course,arm):
    if course=="fixed"and arm in ("links","pool","gru"):
        return h/f"v2wicker{i}"/arm
    return path_for(h,i,course,arm)


def train(h,i,phase,arms,course):
    t0=monotonic()
    raw,series,stats=data(c.deck(i,course))
    assert len(series)==STEPS
    print(i,phase,stats["sequences"],stats["contacts"],round(monotonic()-t0,2),flush=True)
    for arm in arms:
        capacity(h)
        net=cell.make(i,arm)
        settings=configure(i,net,arm,course)
        witness=guard(net,inputs(raw,series[0]))
        assert witness["matched"]
        if phase=="check":
            print(i,arm,settings["params"],settings["state"],witness,flush=True)
            continue
        proof=dict(settings=settings,training=stats,guard=witness)
        path=path_for(h,i,course,arm)
        assert path==previous(h,i,course,arm)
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

def examine(h,i,phase,arms,course):
    panels={f:data(c.held(f))for f in c.TESTS}
    reverse=phase=="replay"
    order=lambda v:list(reversed(v))if reverse else v
    for arm in order(arms):
        start=monotonic()
        path=path_for(h,i,course,arm)
        old=previous(h,i,course,arm)
        net=cell.make(i,arm)
        entry=read(old/"fit.json")["proof"]
        s=configure(i,net,arm,course)
        assert entry["settings"]==(base.configure(i,net)if old!=path else s)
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
                got=choices(net,x,n)
                if ref is not None and f in ref["records"]:assert ref["records"][f][str(j)]==got
                out["records"][f][str(j)]=got
        assert mass(net)==out["model"]
        if reverse:assert out==read(path/"exam.json")["proof"]
        dt=monotonic()-start
        path.mkdir(exist_ok=True,parents=True)
        save(path/(phase+".json"),dict(proof=out,elapsed=dt))
        print(i,course,arm,phase,len(out["records"]),round(dt,2),flush=True)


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
    for course in c.COURSE:
        selected=[a for a in c.ARMS if evaluating or previous(root,seed,course,a)==path_for(root,seed,course,a)]
        (examine if evaluating else train)(root,seed,phase,selected,course)


if __name__=="__main__":main()
