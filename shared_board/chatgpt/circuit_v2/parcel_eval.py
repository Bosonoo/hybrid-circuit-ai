"""Score the same paused electrical state on three continuations, then reverse roles."""
import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import parcel_world as w
    from parcel_cell import Parcel,State,FORMS
    from parcel_train import setup
else:
    from . import parcel_world as w
    from .parcel_cell import Parcel,State,FORMS
    from .parcel_train import setup


def copies():
    r=random.Random(104799)
    values=r.sample(w.HELD,256)
    inputs=np.stack([np.stack([w.optical("Please remember "+item+"."),w.optical("Whom should i repeat?")])
                     for item in values])
    return torch.from_numpy(inputs),torch.from_numpy(w.answers(values))


def paused(m,x):
    s=m.start(len(x))
    state,_=m.advance(x[:,:-3],s)
    # Repeat only at evaluation to ask a different question of the same state.
    prompts=x[:,-3:].flatten(0,1).unsqueeze(1)
    return state,prompts


def predict(m,state,prompts):
    q=State(*(v.repeat_interleave(3,dim=0) for v in state))
    new,logits=m.advance(prompts,q)
    assert torch.isfinite(logits).all()
    assert new.commits.unique().tolist()==[0 if m.plain else int(q.commits[0])+1]
    return logits.reshape(-1,3,3,26)


def assess(logits,gold):
    chars=logits.argmax(-1)
    right=chars==gold
    names=right.all(-1)
    scenarios=names.all(-1)
    both=scenarios.reshape(-1,2).all(1)
    errors=(chars.unsqueeze(2)==gold.unsqueeze(1)).all(-1)
    # Every history has three different people.
    failed=((~names)&errors.any(-1)).sum()
    assert int(names.sum()+failed)==int(errors.sum())
    swaps=errors[:,0,1].sum()+errors[:,1,0].sum()
    return dict(complete=int(both.sum()),pair_total=len(both),
                histories=int(scenarios.sum()),chars=int(right.sum()),name_total=names.numel(),
                names=int(names.sum()),giver=int(names[:,0].sum()),receiver=int(names[:,1].sum()),
                keeper=int(names[:,2].sum()),opposite=int(swaps),role_errors=int(failed),
                other=int((~names).sum()-failed),unchanged=int(names[:,2].reshape(-1,2).all(1).sum()),
                directional=int((names[:,:2].reshape(-1,4)).all(1).sum()),
                valid=names.byte().reshape(-1,6).tolist(),prediction=w.mark(chars.cpu().numpy().astype("uint8")))


def audit(m,x,p,s,out):
    idle,nothing=m.advance(x[:,-4:-3],s,False)
    assert all(torch.equal(x1,x2) for x1,x2 in zip(idle,s)) and not nothing.any()
    buf=io.BytesIO()
    torch.save((m.state_dict(),tuple(s)),buf)
    buf.seek(0)
    net,state=torch.load(buf,weights_only=True)
    new=Parcel(m.form).eval()
    new.load_state_dict(net)
    resumed=State(*state)
    check=predict(new,resumed,p)
    assert torch.equal(out,check)
    assert all(torch.equal(a,b) for a,b in zip(s,resumed))
    before=out.argmax(-1)
    slow=[]
    for i in range(3):
        seq=torch.cat((x[:,:-3],x[:,-3+i][:,None]),1)
        slow.append(m(seq))
    stack=torch.stack(slow,dim=1)
    changed=int((before!=stack.argmax(-1)).sum())
    return dict(max_restart=float((out-check).abs().max()),response_changes=int((before!=check.argmax(-1)).sum()),
                max_batch_drift=float((out-stack).abs().max()),batch_changes=changed,
                events=x.size(1)-3,commits=int(s.commits[0]),silent_drift=0)


def swap(x):
    return x.unflatten(0,(-1,2)).flip(1).flatten(0,1)


@torch.no_grad()
def inspect(m,kind):
    texts=w.fixture() if kind=="fixed" else w.deck(kind)
    inputs,y=w.token_deck(texts)
    x,gold=torch.from_numpy(inputs),torch.from_numpy(y)
    s,p=paused(m,x)
    out=predict(m,s,p)
    clean=assess(out,gold)
    proof=audit(m,x,p,s,out)
    controls={}
    if kind in w.TRAIN+("long",):
        for name,t in (("reset",m.start(len(s.slow))),
                       ("erase_hidden",s._replace(slow=torch.zeros_like(s.slow))),
                       ("switch_hidden",s._replace(slow=swap(s.slow))),
                       ("switch_all",State(*(swap(t) for t in s)))):
            controls[name]=assess(predict(m,t,p),gold)
        if not m.plain:
            for name,t in (("erase",s._replace(bank=torch.zeros_like(s.bank))),
                           ("switch",s._replace(bank=swap(s.bank)))):
                logits=predict(m,t,p)
                controls[name]=assess(logits,gold)
                if name=="switch":
                    controls["rescore"]=assess(logits,swap(gold))
        fullswap=assess(swap(out),gold)
        assert fullswap==controls["switch_all"]
    return dict(clean=clean,proof=proof,controls=controls,kind=kind,
                scene=w.mark(inputs),label=w.mark(y),max_voltage=float(s.slow.abs().max()),
                max_bank=float(s.bank.abs().max()) if not m.plain else 0.)


def run(root,form,seed):
    setup(seed)
    d=root/("v2parcel"+form.lower()+str(seed))
    meta=json.loads((d/"training.json").read_text())
    assert meta["updates"]==2400
    pkt=torch.load(d/"u2400.pt",map_location="cpu",weights_only=True)
    assert pkt["through"]==2400 and pkt["config"]==meta["settings"]
    net=Parcel(form)
    net.load_state_dict(pkt["net"])
    net.eval()
    started=time.perf_counter()
    panels=[inspect(net,k) for k in w.SETS+("fixed",)]
    with torch.no_grad():
        inputs,y=copies()
        copied=int((net(inputs).argmax(-1)==y).all(-1).sum())
    report=dict(form=form,seed=seed,panels=panels,seconds=time.perf_counter()-started,
                copied=copied,denominator=len(y),copy_scene=w.mark(inputs.numpy()),
                model=w.mark(np.frombuffer((d/"u2400.pt").read_bytes(),np.uint8)))
    with (d/"score.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
    print(form,seed,copied,[z["clean"]["complete"] for z in panels],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--wait",type=int,default=0)
    a=p.parse_args()
    deadline=time.monotonic()+a.wait
    while True:
        pending=0
        for seed in (1,2,3):
            for form in FORMS:
                d=a.root/("v2parcel"+form.lower()+str(seed))
                if (d/"score.json").exists():
                    continue
                end=d/"training.json"
                if end.exists() and time.time()-end.stat().st_mtime>2:
                    run(a.root,form,seed)
                else:
                    pending+=1
        if not pending or time.monotonic()>deadline:
            print("awaiting",pending)
            break
        time.sleep(10)
