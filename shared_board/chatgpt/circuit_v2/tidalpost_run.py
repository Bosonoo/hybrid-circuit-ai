"""TIDALPOST. The same learned short-answer circuit with bounded slower evidence."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import estuary_cell as mathbank
from inrush_run import old,w,data,fit,home as source,weights

ARMS=("base","normal","leak","chain","clear","modes")
GAPS=(0,8,16,32)
REPEAT=(1,3)
PLANS=("familiar","both")
KIND=("delayed","gru")
ROWS=24
TRACE=17292
MEM=TRACE+1


def site(h,i):return h/f"v2tidalpost{i}"


def scripts():
    return {name:w.digest(Path(__file__).with_name(name+".py"))for name in
            ("tidalpost_run","inrush_run","estuary_cell","knotwork_cell","secondpost_cell","secondpost_run")}


def kernel():
    ft=lambda a:torch.tensor(a,dtype=torch.float32)
    return ft(mathbank.A),ft(mathbank.L)[:,None,None],ft(mathbank.W)[None,:]


def start(n):
    flat=torch.zeros(n,MEM)
    broad=torch.zeros(4,n,MEM)
    return flat,flat.clone(),broad,broad.clone(),broad.clone()


def step(v,x,g,constants):
    # Every branch sees the very same learned gate. No event class,
    # position, target word, expected correction or question in this step.
    a,freq,_=constants
    simple,leak,slow,clear,modes=v
    rate=g[:,None]
    hold=1.-rate
    add=rate*torch.cat((x.flatten(1),torch.ones_like(rate)),1)
    direct=hold*simple+add
    single=hold*(.875*leak)+add
    # Optimised batched diffusion. All levels use their old neighbours.
    def diffuse(z):
        return (a @ z.flatten(1)).reshape_as(z)
    other=diffuse(slow)
    other[0]=hold*other[0]+add
    cleaned=diffuse(clear)*hold
    cleaned[0]+=add
    modal=(freq*modes)*hold+add
    return direct,single,other,cleaned,modal


def evidence(states,constants):
    simple,leak,slow,clear,modes=states
    other=(constants[2] @ modes.flatten(1)).reshape_as(simple)
    return (simple,simple,leak,slow[0],clear[0],other)


def question(prior,scales,terms,rate,reader,signal,spec):
    memory=prior[:,:TRACE].reshape(-1,132,131)
    charge=prior[:,TRACE]
    state=memory.repeat_interleave(3,0)
    amount=charge.repeat_interleave(3)
    _,look,_=weights(state,terms,rate,amount,"normal"if scales else "base")
    scores=reader.select(look,signal)
    assert torch.isfinite(scores).all()
    hits,ties,_,_=spec.decode(scores)
    return hits.reshape(len(memory),3,-1),ties.reshape(-1,3)


def review(reader,gate,signal,spec,batch,repeats,reverse):
    cases=len(batch)
    states=start(cases)
    constants=kernel()
    _,active=old.m.initial(reader,cases,gate.gru)
    def advance(group):
        nonlocal states,active
        x,_,f=signal.pull(list(group))
        g,active=gate(f,active)
        states=step(states,reader.hear(x),g,constants)
        return g
    waves=[]
    by=[r["messages"]for r in batch]
    for _ in range(repeats):waves.append(advance(a[0]for a in by))
    waves.append(advance(a[1]for a in by))
    results=[]
    for delay in range(33):
        if delay:
            waves.append(advance(old.c.EXTRA[(r["group"]+r["world"]+delay-1)%8]for r in batch))
        if delay not in GAPS:continue
        # Parallel independent continuations. The next input is read only
        # after the earlier state is determined. No probe answer feeds back.
        x,r,f=signal.pull([key for z in batch for key in z["questions"]])
        rate,_=gate(f,active.repeat_interleave(3,0))
        terms=reader.hear(x)
        obs=evidence(states,constants)
        gap=float((obs[-2]-obs[-1]).abs().max())
        assert gap<2e-5 and all(z[:,TRACE].min()>=0 and z[:,TRACE].max()<=1.00001 for z in obs)
        out=dict(delay=delay,gate=torch.stack(waves,1).tolist(),question=rate.reshape(cases,3).tolist(),
             gap=gap,levels=[old.index(z) for z in (*states,active)],answers={})
        order=range(len(ARMS))
        for j in reversed(order)if reverse else order:
            arm=ARMS[j]
            pulse,dispute=question(obs[j],bool(j),terms,rate,reader,r,spec)
            out["answers"][arm]=dict(words=pulse.tolist(),ties=dispute.tolist(),mass=obs[j][:,TRACE].tolist())
        results.append(out)
    return results


def confirm(original,held,batch,panel,reps,records,kind):
    count=0
    if reps!=1 or panel!="both":return count
    for entry in records[:2]:
        k=old.c.PANEL.index("no_gap"if entry["delay"]==0 else"long_gap")
        for j,idx in enumerate(batch):
            row=held[288*k+idx]
            expected=held[288*old.c.PANEL.index("both")+idx]
            assert row["messages"][:2]==expected["messages"][:2]and row["questions"]==expected["questions"]
            assert row["messages"][2:]==tuple(old.c.EXTRA[(row["group"]+row["world"]+s)%8]for s in range(entry["delay"]))
            for arm in ARMS[:2]:
                ref=original["arms"][kind]["outputs"][288*k+idx][arm]
                assert all(entry["answers"][arm][f][j]==ref[f]for f in ("words","ties"))
                count+=1
    return count


@torch.inference_mode()
def run(h,i,phase):
    assert i in (1,2,3) and phase in ("exam","replay")
    t=monotonic()
    data.check(h)
    reader,words,spec,_,held,settings=old.setup(h,i)
    path=old.place(h,i)
    assert old.read(path/"settings.json")==settings
    prior=source(h,i)
    reference=w.read(prior/"replay.json")["proof"]
    assert reference==w.read(prior/"exam.json")["proof"]
    root=site(h,i)
    root.mkdir(exist_ok=True)
    proof=dict(seed=i,source=w.digest(prior/"replay.json"),entry=w.digest(path/"settings.json"),
        files=scripts(),deck=old.c.SIGN(held),lexicon=old.c.SIGN(words),clock=list(GAPS),
        repeats=list(REPEAT),ways=list(ARMS),width=TRACE,threads=torch.get_num_threads(),
        size=ROWS,comparisons={},controls=0)
    reverse=phase=="replay"
    def order(x):return list(reversed(x))if reverse else x
    signals=old.m.Signals(held,words)
    for kind in order(KIND):
        gate=old.init(i,kind)
        proof0=old.read(path/(kind+".json"))
        assert proof0["weights"]==old.digest(path/(kind+".npz")) and proof0["bank"]==old.stamp(reader)
        assert proof0["settings"]==proof["entry"]
        old.word.restore(path/(kind+".npz"),gate)
        gate.eval()
        assert old.stamp(gate)==proof0["final"]
        runs=dict(reader=old.stamp(reader),gate=old.stamp(gate),frozen={})
        for panel in order(PLANS):
            rows=[r for r in held if r["panel"]==panel]
            assert len(rows)==288
            for reps in order(REPEAT):
                index={}
                for batch in order(list(old.groups(list(range(288)),ROWS))):
                    records=review(reader,gate,signals,spec,[rows[j]for j in batch],reps,reverse)
                    proof["controls"]+=confirm(reference["corrections"],held,batch,panel,reps,records,kind)
                    index[str(batch[0])]=records
                f=kind+"_"+panel+"_"+str(reps)
                out=root/(f+".json")
                if reverse or out.exists():assert w.read(out)==index
                else:fit.write(out,index)
                runs["frozen"][f]=w.digest(out)
                print("TIDALPOST",i,phase,f,round(monotonic()-t,2),flush=True)
        assert old.stamp(gate)==runs["gate"]and old.stamp(reader)==runs["reader"]
        proof["comparisons"][kind]=runs
    assert proof["controls"]==2304
    if reverse:assert w.read(root/"exam.json")["proof"]==proof
    out=root/(phase+".json")
    if out.exists():assert w.read(out)["proof"]==proof
    else:fit.write(out,dict(proof=proof,seconds=monotonic()-t))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
