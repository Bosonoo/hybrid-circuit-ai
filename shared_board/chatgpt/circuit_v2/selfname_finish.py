"""Retry SELFNAME with one cue per common batch for TURNBACK's external call."""
from pathlib import Path
import sys
import argparse
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import selfname_run as base
from selfname_run import (read,save,actor,Ask,digest,BODIES,N,PANELS,run_panel)


class SameQuestion(Ask):
    def speak(self,state,queries,eye,rng,cap):
        assert len(queries)==N and isinstance(queries[0],str) and queries==[queries[0]]*N
        # The parent repeats that one string N times. Check for identical input.
        return super().speak(state,queries[0],eye,rng,cap)


def folder(h,a,i):
    return base.folder(h,a,i)/"common"


def method(h,a,i):
    parent=base.method(h,a,i)
    return dict(**parent,interface=digest(Path(__file__)))


@torch.inference_mode()
def run(h,a,i,restart=False):
    cfg=method(h,a,i)
    p=folder(h,a,i)
    if not restart:
        p.mkdir(parents=True,exist_ok=True)
        save(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    w,lens,tiles,info=actor(h,a,i,cfg)
    aligned=SameQuestion(w.reader,w.port,w.pins,w.field,w.control)
    tag={k:run_panel(p,cfg,k,(aligned,lens,tiles,info),restart) for k in PANELS}
    receipt=dict(settings=digest(p/"settings.json"),reports=tag)
    if not restart:
        save(p/"result.json",receipt)
    assert read(p/"result.json")==receipt
    if restart:
        save(p/"restart.json",dict(receipt=digest(p/"result.json"),replayed=cfg["repeat"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=BODIES)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
