"""POSTCUT. Examiner-only replay using observed gates and counterfactual writes."""
from pathlib import Path
import sys
import os
from time import perf_counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondpost_fit as prior
from secondpost_fit import c,m,room,digest,read,save,stamp
from secondpost_run import controls


def place(h,i):return h/("v2postcut"+str(i))


def restored(p,name):
    f=p/(name+"_exam.json")
    z=read(f)["proof"]
    ref=p/(name+"_replay.json")
    assert read(ref)["exam"]==digest(f)
    assert read(ref)["signature"]==c.SIGN(z)
    return z,digest(ref)


def intervene(reader,signals,rows,record,oracle,decoder,reverse):
    # Hidden data can only choose replacement levels and score the trials.
    # No re-fitting. Preserve the one-shot writer's actual floating gates.
    ordinary=torch.tensor([r["g"]for r in record])
    target=prior.teacher(rows)
    assert ordinary.shape==target.shape and torch.equal(target,torch.tensor([r["g"]for r in oracle]))
    q=torch.tensor([r["q"]for r in record]).flatten()
    assert not torch.tensor([r["q"]for r in oracle]).any()
    contact=[reader.hear(signals.pull(parts)[0])for parts in zip(*(r["messages"]for r in rows),strict=True)]
    questions,recency,_=signals.pull([s for r in rows for s in r["questions"]])
    content=reader.hear(questions)
    n=len(rows)
    want=torch.tensor([signals.table[t]for r in rows for t in r["target"]])
    gold=decoder.words[want]
    yes=torch.zeros(n*3,dtype=torch.long)
    result=[None]*16
    seen={}
    # Masks 1 and 2 refer to the first and second messages. Bit 4
    # covers every intermediate distraction, even a zero-length gap.
    for mask in (reversed(range(16))if reverse else range(16)):
        key=mask&7
        if key not in seen:
            field=reader.initial(n)
            for j,x in enumerate(contact):
                level=target if mask&(1<<min(2,j))else ordinary
                g=level[:,j,None,None]
                field=(1-g)*field+g*x
            seen[key]=field
        held=seen[key].repeat_interleave(3,0)
        _,view=m.combine(held,content,torch.zeros_like(q)if mask&8 else q)
        logits=reader.select(view,recency)
        assert torch.isfinite(logits).all()
        ids,ties,_,_=decoder.decode(logits)
        right=ids.eq(gold).all(1)&~ties
        yes+=right.long()*(1<<mask)
        if mask in (0,15):
            ref=oracle if mask else record
            assert ids.reshape(n,3,-1).tolist()==[z["words"]for z in ref]
            assert ties.reshape(n,3).tolist()==[z["ties"]for z in ref]
        result[mask]=c.SIGN([ids.tolist(),ties.tolist()])
    return yes.view(n,3).tolist(),c.SIGN(result)


@torch.no_grad()
def run(h,i,mode):
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("exam","replay")
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    t=perf_counter()
    p=prior.place(h,i)
    reader,words,decoder,_,cases,spec=prior.setup(h,i)
    assert spec==read(p/"settings.json")
    original,f=restored(p,"delayed")
    oracle,g=restored(p,"examiner")
    for z in (original,oracle):
        assert z["settings"]==digest(p/"settings.json")and z["model"]==digest(p/"delayed.json")
    assert stamp(reader)==spec["bank"]
    signals=m.Signals(cases,words)
    arm=prior.init(i,"delayed")
    prior.word.restore(p/"delayed.npz",arm)
    assert stamp(arm)==read(p/"delayed.json")["final"]and not arm.gru
    batches=list(prior.groups(list(range(len(cases))),24))
    series=[None]*len(cases)
    seals={}
    reverse=mode=="replay"
    out=place(h,i)
    out.mkdir(exist_ok=True)
    for n,idx in enumerate(reversed(batches)if reverse else batches):
        if n%12==0:room(h)
        rows=[cases[j]for j in idx]
        learned,ideal=([z["outputs"][j]for j in idx]for z in (original,oracle))
        _,query,_,writes=controls(arm,reader,signals,rows,"delayed")
        assert query.tolist()==[s["q"]for s in learned]and writes.tolist()==[s["g"]for s in learned]
        gains,identity=intervene(reader,signals,rows,learned,ideal,decoder,reverse)
        for j,r in zip(idx,gains,strict=True):series[j]=r
        seals[str(idx[0])]=identity
        if n%24==23:print("POSTCUT",i,mode,n+1,round(perf_counter()-t,2),flush=True)
    assert all(series)and stamp(reader)==spec["bank"]
    proof=dict(seed=i,original=f,examiner=g,switch=original["model"],origin=spec["bank"],
               deck=spec["data"],code=digest(Path(__file__)),ready=digest(p/"settings.json"),
               masks=series,answers=seals)
    receipt=out/"exam.json"
    seconds=perf_counter()-t
    if reverse:
        assert read(receipt)["proof"]==proof
        save(out/"replay.json",dict(exam=digest(receipt),verified=c.SIGN(proof),seconds=seconds))
    elif receipt.exists():assert read(receipt)["proof"]==proof
    else:save(receipt,dict(seconds=seconds,proof=proof))
    print("POSTCUT",mode,len(series),len(seals),c.SIGN(proof))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
