"""Fixed exposure practice needs no refit. Evaluate the saved weights twice."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time

import torch

import beat_world as w
from beat_cell import ARMS
import checkpoint as ck
from fit_beat import evaluate,params,resume
from pulse_beat import Pulse
from trainer import now
from visit_full import fp


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(usd=0.,os_input=False,sources=ck.source(),at=now()))
    results=[]
    for seed in (1,2,3):
        for arm in ARMS:
            head=f"v2beatbase{arm}{seed}"
            p=ck.private(head)
            before=json.loads((p/"beat.json").read_bytes())
            tick=time.perf_counter()
            net,_,data=resume(before["checkpoint"])
            assert not before["mixed"] and data["step"]==w.STEPS
            assert fp(before["checkpoint"])==before["sha256"]
            new=Pulse(arm,seed)
            new.load_state_dict(data["model"],strict=True)
            assert params(net)==params(new)==before["digest"]
            control=json.loads((p/"after.json").read_bytes())
            revised=evaluate(new,True)
            checks=0
            for c,r in zip(control,revised,strict=True):
                assert c["stimulus"]==r["stimulus"]
                if arm=="gru" or c["clamp"] or c["schedule"]=="20ms":
                    assert c==r
                    checks+=1
            ck.record(folder/f"{arm}_{seed}.json",revised)
            results.append(dict(run=head,seed=seed,arm=arm,checkpoint=before["checkpoint"],
                         sha256=before["sha256"],practice=before["practice_proof"],
                         steps=0,matched=checks,seconds=time.perf_counter()-tick))
            print(seed,arm,checks,flush=True)
    ck.record(folder/"pulse.json",dict(fits=results,usd=0.,os_input=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
