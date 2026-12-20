"""COMPASSR. Original COMPASS examination and matched new shifted labels."""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compassr_train as school
from compass_world import make,Display,d,PANELS
from compass_cell import MODES,PARENTS
from compass_run import trial,tests as previous,save,trace_key,MAIN,PROBES

EARLIER=("olddirect","oldheld")


def tests():
    yield from previous()
    for deck in school.FRESH:
        for mode in (*EARLIER,*MODES):
            yield deck,mode,"normal"


def setup(cfg,hashes,earlier):
    return dict(settings=school.signature(cfg),models=hashes,older=earlier,
       program={k:school.receipt(k) for k in ("compass_run","compassr_run")},
       trials=[list(q) for q in tests()])


@torch.no_grad()
def run(root,arm,seed):
    core,nets,cfg=school.restore(root,arm,seed)
    other,earlier,original=school.original.restore(root,arm,seed)
    assert cfg["parent"]==original["parent"]==school.old.compare(other)
    path=root/("v2compassr"+arm+str(seed))
    path.mkdir(exist_ok=True)
    stamp=setup(cfg,{m:school.raw_weights(n) for m,n in nets.items()},
                    {m:school.raw_weights(n) for m,n in earlier.items()})
    if not (path/"settings.json").exists():
        school.store(path/"settings.json",stamp)
    assert school.load(path/"settings.json")==stamp
    now=time.monotonic()
    complete={}
    for deck,mode,probe in tests():
        name="_".join((deck,mode,probe))
        out=path/(name+".json")
        tape=out.with_suffix(".npz")
        if not out.exists():
            t=time.monotonic()
            scene=school.added(deck) if deck in school.FRESH else make(deck)
            assert d.proof(scene)==cfg["panels"][deck]
            donor=None
            if probe=="crosslayout":
                with np.load(path/"regular_held_normal.npz",allow_pickle=False) as old:
                    donor=torch.from_numpy(old["current"][0])
            m=mode.removeprefix("old")
            net=earlier[m] if mode in EARLIER else nets.get(m,nets["direct"])
            trace,check=trial(core,net,scene,m,probe,donor)
            if probe=="sham":
                assert trace_key(trace)==school.load(path/("_".join((deck,mode,"normal"))+".json"))["key"]
            save(tape,trace)
            school.store(out,dict(deck=deck,mode=mode,probe=probe,key=trace_key(trace),
                     scenes=d.proof(scene),code=school.signature(stamp),trace=school.digest(tape),
                     replay=check,seconds=time.monotonic()-t))
        doc=school.load(out)
        assert doc["code"]==school.signature(stamp) and doc["trace"]==school.digest(tape)
        complete[name]=school.digest(out)
    assert school.old.compare(core)==cfg["parent"]
    if not (path/"complete.json").exists():
        school.store(path/"complete.json",complete)
    assert school.load(path/"complete.json")==complete
    print(arm,seed,len(complete),round(time.monotonic()-now,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
