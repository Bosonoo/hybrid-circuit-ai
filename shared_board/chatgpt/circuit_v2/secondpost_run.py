"""SECONDPOST. Restore the frozen gate in a new process and score three forks."""
from pathlib import Path
from time import perf_counter
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondpost_fit import (read,save,digest,stamp,index,groups,room,
     place,init,setup,advance,ask,teacher,word,c,m)


def controls(net,reader,features,cases,arm):
    # Main and trained comparisons process no control identifiers or labels.
    # Hold-first and oracle are examiner interventions from the start.
    special=None
    if arm=="hold":
        special=torch.zeros(len(cases),len(cases[0]["messages"]))
        special[:,0]=1
    if arm=="examiner":special=teacher(cases)
    if arm=="temporary":
        state=m.initial(reader,len(cases),False)
        gs=state[0].new_zeros(len(cases),len(cases[0]["messages"]))
    else:state,gs=advance(net,reader,features,cases,arm,special)
    if arm=="exchange":
        # Swap revision and suggestion. Leave the third account intact as a sham.
        ix=torch.arange(len(cases)).reshape(-1,3)[:,[1,0,2]].flatten()
        state=tuple(x[ix]for x in state)
    if arm=="erase":state=tuple(torch.zeros_like(x)for x in state)
    if arm in ("hold","examiner"):
        q=features.pull([msg for r in cases for msg in r["questions"]])
        z=state[0].repeat_interleave(3,0)
        g=torch.zeros(len(z))
        _,u=m.combine(z,reader.hear(q[0]),g)
        v=reader.select(u,q[1])
        return v,g.reshape(-1,3),state,gs
    v,weights=ask(net,reader,features,cases,arm,state)
    return v,weights,state,gs


@torch.no_grad()
def evaluate(h,i,reader,spec,held,features,arm,seal,reverse):
    p=place(h,i)
    name=arm if arm in c.ARMS else "delayed"
    receipt=p/(name+".json")
    rec=read(receipt)
    assert rec["bank"]==stamp(reader)and rec["settings"]==seal
    assert rec["weights"]==digest(p/(name+".npz"))
    valve=init(i,name)
    word.restore(p/(name+".npz"),valve)
    valve.eval()
    assert stamp(valve)==rec["final"]
    t=perf_counter()
    parts=list(groups(list(range(len(held))),24))
    out=[None]*len(held)
    seals={}
    for batch in reversed(parts)if reverse else parts:
        rows=[held[j]for j in batch]
        assert len({z["panel"]for z in rows})==1
        scores,qgate,state,gate=controls(valve,reader,features,rows,arm)
        assert torch.isfinite(scores).all()
        seals[str(batch[0])]=[index(x)for x in state]
        pieces,ties,_,_=spec.decode(scores)
        for n,key in enumerate(batch):
            k=3*n
            out[key]=dict(words=pieces[k:k+3].tolist(),ties=ties[k:k+3].tolist(),
                          g=gate[n].tolist(),q=qgate[n].tolist())
    assert stamp(valve)==rec["final"]and stamp(reader)==rec["bank"]and all(out)
    proof=dict(settings=seal,seed=i,arm=arm,model=digest(receipt),review=seals,outputs=out)
    file=p/(arm+"_exam.json")
    timing=perf_counter()-t
    if reverse:
        assert read(file)["proof"]==proof
        save(p/(arm+"_replay.json"),dict(seconds=timing,exam=digest(file),signature=c.SIGN(proof)))
    elif file.is_file():assert read(file)["proof"]==proof
    else:save(file,dict(proof=proof,seconds=timing))
    print(i,arm,"replay"if reverse else"exam",len(out),round(timing,2),flush=True)


def run(h,i,mode):
    assert mode in ("exam","replay")
    p=place(h,i)
    reader,words,spec,train,held,setting=setup(h,i)
    assert read(p/"settings.json")==setting
    seal=digest(p/"settings.json")
    features=m.Signals(held,words)
    for a in c.TESTS:
        room(p)
        z=p/(a+"_"+mode+".json")
        if z.is_file():
            old=p/(a+"_exam.json")
            assert read(old)["proof"]["settings"]==seal
            if mode=="replay":assert read(z)["exam"]==digest(old)
        else:evaluate(h,i,reader,spec,held,features,a,seal,mode=="replay")


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
