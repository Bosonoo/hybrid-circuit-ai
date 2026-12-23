"""BEFOREWORD cross-reader diagnostic. Never qualifies as an identical parent.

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


from beforeword_large import restored
from cuebookr_lineage import actual


@torch.inference_mode()
def run(h,a,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert a==LARGE and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior,p=experiment.folders(h,a,i)
    root=h/("v2beforewordcross"+a+str(i))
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
    net,fitted,raw,gate,match=actual(h,a,i,experiment)
    assert w.flat(net)==settings["author"] and w.flat(fitted)==settings["reader"] and not match
    assert w.flat(gate)!=settings["reader"]
    current,checks=restored(p,i,settings,record)
    exam=b.pack.prompts(h,i)
    draws=torch.tensor(exam["noise"],dtype=torch.float64)
    tok=Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    table=starts(tok)
    mask=torch.tensor(exam["legal"],dtype=torch.bool)
    assert all(bool(mask[t])for group in table.values()for t in group)
    clock=r.Clock(net,"cpu")
    sight=view.Sight(gate,raw)
    meta=dict(actor=a,seed=i,matched=False,trained_reader=w.flat(fitted),portable=checks,author=w.flat(net),prior=w.digest(prior/"exam.json"),
              reader=w.flat(gate),training=w.digest(p/"training.json"),starts=list(table.values()),
              deck=w.stamp(exam),clock=clock.proof,settings=record["settings"],arms=list(ARMS),
              code={s:w.digest(Path(__file__).parent/(s+".py"))for s in
                ("beforeword_run","beforeword_large","beforeword_cross","cuebookr_lineage","cuebookr_run","verbclock","incharacter_cases")},panels={})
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
