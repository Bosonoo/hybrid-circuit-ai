"""Reload the exact REST weights and compare in a virtual keyboard only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import assembly
import contract as io
import checkpoint as ck
import keyworld
import ktask
from fit_mature import parent_check
from rest_exposure import Card,Exposure
from rest_hand import Rest
from rest_keys import RestKeys
from rest_test import NEW,cards as original_cards
from trainer import now

ADDITIONAL=22087111


def strings():
    used={v for k in ktask.ORIGINS for v in ktask.subjects(k)}
    original=keyworld.case_strings(NEW,1000,practice=True,exclude=used)
    used.update(original)
    unseen=keyworld.case_strings(ADDITIONAL,1000,practice=True,exclude=used)
    assert len(set(unseen))==len(set(original))==1000 and not used.intersection(unseen)
    return original,unseen


def cards(net,device,cases,origin,fixed):
    # Copied from rest_test for the new-age stress. Only the age distribution changes.
    assert origin==ADDITIONAL and not fixed
    rows=[]
    later=[]
    deck=Exposure(device)
    ruler=np.random.default_rng(origin+79)
    ages=ruler.choice([5,15,30,60,90,150],len(cases))
    batch=min(100,len(cases))
    assert len(cases)%batch==0
    deck.age=torch.zeros(batch,device=device)
    loop=None
    for i in range(0,len(cases),batch):
        deck.age.copy_(torch.as_tensor(ages[i:i+batch],device=device)*.001)
        task=keyworld.make(cases[i:i+batch],origin,"stale",device,i)
        if loop is None:
            loop=Card(net,deck,task,not fixed)
        initial=keyworld.start(net,task)
        log,_=loop.run(task,initial,steps=16)
        tape=log.cpu()
        distances=tape[:,:,-1].sum(1).tolist()
        rows.extend(dict(index=i+j,age=int(ages[i+j]),proposed=int(q[:,4].sum()),
            buttons=int(q[:,3].sum()),keys=int(q[:,9].sum()),applied_keys=int(q[:,1].sum()),
            distance=d,travel=bool(d>.001)) for j,(q,d) in enumerate(zip(tape,distances,strict=True)))
        # Do not reset the agent, the cursor or the page. Only the
        # environment resumes delivering new frames at time 16.
        new=task._replace(negative=task.negative*0)
        active=io.detach(loop.state,True)
        echo,_=loop.run(new,active,steps=128)
        later.extend(ktask.score(new,loop.state,echo[:,:,:len(ktask.COUNTS)],i))
    total=lambda k:sum(r[k] for r in rows)
    return dict(origin=origin,n=len(rows),fixed=fixed,proof=hashlib.sha256(b"\xff".join(cases)).hexdigest(),
        proposals=total("proposed"),attempts=sum(r["proposed"]>0 for r in rows),moved=total("travel"),
        path=total("distance"),buttons=total("buttons"),keys=total("keys"),applied_keys=total("applied_keys"),
        fresh=ktask.digest(later) if later else None,ready=not any(total(k) for k in
                ("proposed","travel","buttons","keys","applied_keys")),rows=rows,
        failures=[dict(index=r["index"],length=r["length"],kind=r["failure"]) for r in later if not r["complete"]])


@torch.no_grad()
def test(seed,device,phase):
    torch.set_num_threads(1)
    source=ck.private("v2rest"+str(seed))
    item=source.name+"/u001000.pt"
    spec=parent_check(item,"rest.json")
    before=json.loads((source/"settings.json").read_bytes())
    code=ck.source()
    for k in ("rest_hand.py","rest_test.py","contract.py","rest_exposure.py","ktask.py","keyworld.py"):
        assert code[k]==before["sources"][k],k
    assert spec["seed"]==seed and spec["stage"]=="rehearse_rest" and before["device"]=="cpu"
    start=time.perf_counter()
    net,weights=assembly.load(item,device)
    assert type(net) is Rest
    if phase!="parent":
        del net
        ck.initialise(seed)
        net=RestKeys(seed)
        net.load_state_dict(weights["model"],strict=True)
        net.core.refresh()
        net=net.to(device).eval()
    assert all(torch.equal(v,net.state_dict()[k].cpu()) for k,v in weights["model"].items())
    folder=ck.private(f"v2restkeys{seed}{device}{phase}")
    old,new=strings()
    base=json.loads((source/"rest_novel.json").read_bytes())
    assert base["proof"]==hashlib.sha256(b"\xff".join(old)).hexdigest()
    folder.mkdir(exist_ok=False)
    meta=dict(device=device,seed=seed,phase=phase,parent=item,sha256=spec["sha256"],
              os_input=False,steps=0,usd=0.,at=now(),sources=code)
    ck.record(folder/"settings.json",meta)
    if phase=="fresh":
        trial=cards(net,device,new,ADDITIONAL,False)
    else:
        trial=original_cards(net,device,old,NEW,False)
        assert trial["proof"]==base["proof"]
        assert [q["age"] for q in trial["rows"]]==[q["age"] for q in base["rows"]]
    trial["seconds"]=time.perf_counter()-start
    ck.record(folder/"result.json",trial)
    print(seed,phase,trial["ready"],trial["keys"],trial["fresh"]["complete"],
          trial["fresh"]["wrong_field"],round(trial["seconds"],3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    cli.add_argument("--phase",choices=("parent","repeat","fresh"),required=True)
    a=cli.parse_args()
    test(a.seed,a.device,a.phase)
