"""BEFOREWORD. Cross-platform reload for the three remote large parents.

An author never sees an alternative label in ordinary generation. This file
restores complete trained tensor values for frozen examination. It is not a
claim that random initialisation replays between operating systems.
"""
from pathlib import Path
import sys
import os
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from beforeword_run import (w,b,r,experiment,view,room,Tokenizer,ARMS,LARGE,
                            starts,frozen,local)
import cuebookr_fit as learn


def restored(p,i,cfg,fit):
    # Validate all local inputs, both ends and the remote replay. Nothing is
    # seeded to fill in missing values. Shape and every byte must be present.
    assert cfg["framework"]=="2.9.1+cu128" and cfg["rng"]==learn.RNG
    assert cfg["seed"]==i and cfg["rank"]==192
    assert w.digest(p/"settings.json")==fit["settings"]
    block=w.read(p/"exam.json")["proof"]
    assert block==w.read(p/"replay.json")["proof"]
    assert block["learnt"]==w.digest(p/"training.json") and block["teacher"]==cfg["author"]
    out={}
    tests={}
    for k in ("linked","permuted"):
        net=learn.current(i,torch.tensor(cfg["active"])).eval().requires_grad_(False)
        a=fit["records"][k]
        hashes=dict(local_initial=w.flat(net),fit_initial=a["first"],final=a["last"])
        assert a["first"]==fit["records"]["linked"]["first"]
        assert a["size"]==net.count==cfg["parameters"] and not net.terminal.weight.any()
        assert len(a["last"])==64 and a["first"]!=a["last"]
        w.load_flat(p/(k+".f32"),net,net.count,a["last"])
        assert net.terminal.weight.any() and w.flat(net)==hashes["final"]
        out[k]=net
        tests[k]=hashes
    assert tests["linked"]["local_initial"]==tests["permuted"]["local_initial"]
    return out,tests


@torch.inference_mode()
def run(h,a,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert a==LARGE and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior,p=experiment.folders(h,a,i)
    root=h/("v2beforeword"+a+str(i))
    reverse=mode=="replay"
    if mode!="sample" and not reverse:root.mkdir(exist_ok=True)
    now=monotonic()
    room.wait_disk(h)
    if a==LARGE:assert (h/("v2dramaturgyr"+str(i))/"marks.json").exists()
    settings=w.read(p/"settings.json")
    record=w.read(p/"training.json")
    assert w.digest(p/"settings.json")==record["settings"] and settings["seed"]==i
    assert settings["prior"]["modules"]==view.provenance(prior)["modules"]
    reference=w.read(prior/"exam.json")["proof"]
    assert w.read(prior/"replay.json")["proof"]==reference
    net,gate,raw,_,_=experiment.load(h,a,i)
    assert w.flat(net)==settings["author"] and w.flat(gate)==settings["reader"]
    current,checks=restored(p,i,settings,record)
    exam=b.pack.prompts(h,i)
    draws=torch.tensor(exam["noise"],dtype=torch.float64)
    tok=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    table=starts(tok)
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    assert all(bool(mask[t])for group in table.values()for t in group)
    clock=r.Clock(net,"cpu")
    sight=view.Sight(gate,raw)
    meta=dict(actor=a,seed=i,portable=checks,author=w.flat(net),prior=w.digest(prior/"exam.json"),
              reader=w.flat(gate),training=w.digest(p/"training.json"),starts=list(table.values()),
              deck=w.stamp(exam),clock=clock.proof,settings=record["settings"],arms=list(ARMS),
              code={s:w.digest(Path(__file__).parent/(s+".py"))for s in
                ("beforeword_run","beforeword_large","cuebookr_run","verbclock","incharacter_cases")},panels={})
    for t,idx in enumerate(reversed(r.RANGE) if reverse else r.RANGE,1):
        room.wait_disk(h)
        name=r.part(idx)
        source=prior/("learned_"+name)
        assert w.digest(source)==reference["results"]["learned"][name]
        story=w.read(source)["output"]["story"]
        rows=frozen(clock,gate,current,sight,exam,mask,draws,tok,table,idx,story["ids"])
        rows.update(source=w.digest(source),same_start=int(rows["start"]==story["start"]))
        if mode=="sample":
            print("sample",a,i,len(rows["rows"]),sum(x["eligible"]for x in rows["rows"]),flush=True)
            return
        if reverse:assert (root/name).exists()
        meta["panels"][name]=local(root/name,rows)
        if t in (1,8,16):print(a,i,t,round(monotonic()-now,2),flush=True)
    assert w.flat(net)==meta["author"] and w.flat(gate)==meta["reader"]
    if reverse:assert w.read(root/"exam.json")["proof"]==meta
    f=root/(mode+".json")
    if f.exists():assert w.read(f)["proof"]==meta
    else:w.write(f,dict(proof=meta,seconds=monotonic()-now))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
