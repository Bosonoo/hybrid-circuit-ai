"""WINGCASE. Inspect frozen SIGNPOSTR trials. Only a recorder wraps the original tick."""
from pathlib import Path
import os,sys,json,time,shutil
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import signpostr_run as r
import signpost_cell as cell

TOL=1.e-5


def site(h,i):return h/f"v2wingcase{i}"


def scripts():
    return {k:r.digest(Path(__file__).with_name(k+".py")) for k in
      ("wingcase_run","signpostr_run","signpostr_train","signpostr_world","signpost_cell",
       "signpost_run","signpost_grade","signpost_world","signpost_train")}


class Record:
    def __init__(self,net):
        self.net=net
        self.steps=[]
        self.initial=net.initial

    def tick(self,hand,image,state):
        result=self.net.tick(hand,image,state)
        mark=cell.see(image)[5]
        if mark.any():
            self.steps.append((state.memory,state.eligibility,mark,result[1].memory))
        return result


def change(net,current,key,mark):
    gate=net.gates
    x=torch.cat((key,mark),-1)
    u,v,w=F.linear(x,gate.weight_ih,gate.bias_ih).chunk(3,-1)
    s,t,z=F.linear(current,gate.weight_hh,gate.bias_hh).chunk(3,-1)
    enabled=mark.amax(1,keepdim=True)>0
    proposal=(w+z*(u+s).sigmoid()).tanh()
    keep=(v+t).sigmoid()
    speed=1-keep
    if net.kind=="signed":
        hold,deposit=1-speed*key.abs(),(speed*key)*proposal
    else:
        hold,deposit=keep,speed*proposal
    return torch.where(enabled,hold,1.),torch.where(enabled,deposit,0.)


def scalar_reference(net,log,wave,target,order,kind):
    assert cell.GAIN==14 and cell.SIZE==32 and net.kind==kind
    assert len(log.steps)==5
    first=log.steps[0][0]
    assert not first.any()
    # The examiner fixes values for the original option pair. No target goes back to the tick.
    deck=log.art
    value=net.encode(torch.tensor(deck,dtype=first.dtype))
    idx=torch.arange(len(target))
    contrast=(value[idx,target]-value[idx,1-target]).double()
    d=contrast*(cell.GAIN/cell.SIZE)
    def gap(x):return (x.double()*d).sum(1)
    ones=torch.ones_like(d)
    maximum=0.
    survive=first.double()
    later=first.double()
    steps=[]
    for j,(before,key,mark,after) in enumerate(log.steps):
        assert not j or torch.equal(before,log.steps[j-1][-1])
        hold,deposit=change(net,before,key,mark)
        assert torch.isfinite(hold).all()and hold.min()>=0 and hold.max()<=1
        r64,delta=hold.double(),deposit.double()
        programmed=r64*before.double()+delta
        raw=gap(before)
        out=gap(after)
        decay=gap((r64-ones)*before.double())
        incoming=gap(delta)
        if j==0:survive=after.double()
        else:
            survive=r64*survive
            later=r64*later+delta
        residual=torch.stack(((programmed-after.double()).abs().amax(1),
                  (out-(raw+decay+incoming)).abs(),(out-gap(survive)-gap(later)).abs(),
                  (after.double()-survive-later).abs().amax(1)),1).amax(1)
        maximum=max(maximum,float(residual.max()))
        assert maximum<TOL
        overlap=F.cosine_similarity(contrast,key.double(),dim=1).abs()
        steps.append(torch.stack((raw,decay,incoming,out,gap(survive),gap(later),overlap,residual,
                          mark.any(1).double()),1).tolist())
    reads=[]
    target=np.asarray(target)
    for j in (0,1):
        again="again"+str(j)
        scores=wave[again+"_q"]
        side=target^order^j
        old=np.arange(len(side))
        raw=scores[old,side].astype(float)-scores[old,1-side]
        maximum=max(maximum,float(np.max(np.abs(raw-out.numpy()))))
        reads.append(raw.tolist())
    assert maximum<TOL
    return dict(steps=steps,again=reads,residual=maximum)


def evaluate(h,i,kind,split):
    p=r.directory(h,kind,i)
    cfg=r.metadata(h,kind,i)
    a=r.paths(h,kind,i,"crowd",split,"contrast")
    original=r.read(a)
    assert r.read(p/"conditions.json")==cfg
    assert r.read(p/"exam.json")["trials"]["contrast_"+split+"_crowd"]==r.digest(a)
    stats,stages,pairs=r.check(original,a,cfg,"contrast",split,"crowd")
    net,hand,_=r.restore(h,kind,i)
    before=[r.raw_weights(q)for q in (net,hand)]
    observer=Record(net)
    waves,meta=r.trial(observer,hand,"crowd",split)
    assert before==[r.raw_weights(q)for q in (net,hand)]
    assert meta==original["inputs"]
    assert r.stamp(*(waves[k]for k in sorted(waves)))==original["evidence"]
    with np.load(a.with_suffix(".npz"),allow_pickle=False)as archive:
        assert set(waves)==set(archive.files)and all(np.array_equal(waves[k],archive[k])for k in waves)
    _,rounds,_,target,order=r.select("crowd",split)
    observer.art=rounds[0][0]
    measured=scalar_reference(net,observer,waves,target,order,kind)
    def yes(z):
        return np.asarray(z,dtype=int).tolist()
    valid=np.logical_and.reduce([stages["pick"+str(j)]["valid"]for j in range(5)])
    succeed=[yes(stages["again"+str(j)]["correct"])for j in (0,1)]
    chosen=[yes(stages["again"+str(j)]["preferred"])for j in (0,1)]
    ok=[yes(stages["again"+str(j)]["valid"])for j in (0,1)]
    return dict(seed=i,kind=kind,panel=split,weights=before[0],hand=before[1],
              evidence=original["evidence"],trace=original["trace"],file=r.digest(a),
              valid=yes(valid),correct=succeed,chosen=chosen,executed=ok,pairs=yes(pairs["complete"]),
              complete=stats["complete"],**measured)


@torch.inference_mode()
def run(h,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert shutil.disk_usage(h).free>17*1024**3
    assert i in (1,2,3)and phase in ("check","exam","replay")
    root=site(h,i)
    start=time.monotonic()
    tasks=[(k,p)for k in ("signed","gru")for p in ("old","new")]
    proof=dict(seed=i,scripts=scripts(),data={})
    for k,p in reversed(tasks)if phase=="replay"else tasks:
        if phase=="check"and p!="old":continue
        z=evaluate(h,i,k,p)
        proof["data"][k+"_"+p]=z
        print("WINGCASE",i,phase,k,p,z["complete"],z["residual"],flush=True)
    if phase=="check":return
    root.mkdir(exist_ok=True)
    if phase=="replay":assert r.read(root/"exam.json")["proof"]==proof
    out=root/(phase+".json")
    if out.exists():assert r.read(out)["proof"]==proof
    else:r.store(out,dict(proof=proof,seconds=time.monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
