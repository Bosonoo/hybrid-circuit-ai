"""GALLEYR. Physical delivery using the original camera, hand and protocol."""
import argparse
from pathlib import Path
import time
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_run import source,digest
from keyway_world import atlas
from galley_run import Prompt,trip,direct,codes,reason,grade,state_distance
from galley_measure import materials,items
from galley_tune import FAMILIES


@torch.inference_mode()
def run(root,arm,seed,panel):
    name=arm+str(seed)
    histories,condition,FROZEN,SEED=items(panel)
    baseline=json.loads((root/("v2galleymeasureafter"+name)/"score.json").read_bytes())
    start=time.monotonic()
    actor,reader=materials(root,arm,seed,True)
    assert actor.proof==baseline["config"] and baseline[panel]["hash"]==FROZEN
    bank,stamp=atlas(root)
    folder=root/("v2galleyr"+panel+name)
    folder.mkdir()
    cfg=dict(panel=panel,run=name,seed=seed,exam=FROZEN,split=SEED,bank=stamp,**actor.proof,
             program=source("galleyr_run"),protocol=source("galley_run"),
             cases=source("galley_fresh" if panel=="fresh" else "galley_cases"),cell=source("galley_cell"),
             scene=source("keyway_world"),handcell=source("keywayr_cell"),handprior=source("keyway_cell"))
    with (folder/"settings.json").open("x") as fp:
        json.dump(cfg,fp)
    results=[]
    words=[]
    with (folder/"turns.jsonl").open("x") as log:
        for i,(group,j,visit) in enumerate(histories()):
            base=None
            state=actor.birth()
            active=True
            restored=False
            for step,(prompt,target) in enumerate(visit):
                reply,base,valid=direct(reader,base,prompt,actor.port)
                direct_text=reply["text"]
                actual=condition(i,step)
                signals=dict(index=i,group=group,version=j,turn=step,delay=actual["delay"],drop=int(actual["drop"]),
                             eligible=int(valid),direct_end=int(reply["reason"]=="end"),direct_len=len(direct_text),
                             direct_ok=int(grade(group,target,direct_text)["exact"] and valid),
                             expected=digest(direct_text.encode()),pieces=reply["n"])
                assert all(baseline[panel]["rows"][2*i+step][key]==v for key,v in signals.items()
                           if key not in ("drop","delay"))
                before=state
                world=Prompt(bank,actual,prompt)
                other=-1
                if active:
                    world,state,tape,tests=trip(actor,state,world,not restored)
                    restored=restored or bool(tests["restart"])
                else:
                    tape=np.empty((0,3),np.float32)
                    tests=dict(first="",tail=0,extra=0,late=0,over=0,metadata=0,restart=0,withdraw=0)
                seen=active and np.array_equal(state.prompt,codes(prompt))
                safe=not (world.early or world.wrong_field or world.down or world.pending or
                          tests["extra"] or tests["late"] or tests["over"])
                written=bool(world.done and world.send==direct_text==world.text)
                exact=bool(valid and written and safe)
                distance=state_distance(base,state.language) if exact else -1.
                if exact:
                    assert distance<=.0001 and state.settled and tests["tail"]==32
                if active and valid and not exact:
                    second=Prompt(bank,condition(i,step,True),prompt)
                    check,_,alt,_=trip(actor,before,second,False)
                    other=int(check.done and check.send==direct_text==check.text and not check.early)
                    with (folder/f"retry_{i:02}_{step}.npy").open("xb") as fp:
                        np.save(fp,alt,allow_pickle=False)
                checked=grade(group,target,world.send)
                right=bool(checked["exact"] and exact)
                fail=reason(state,active,seen,valid,exact,right,world,safe)
                with (folder/f"path_{i:02}_{step}.npy").open("xb") as fp:
                    np.save(fp,tape,allow_pickle=False)
                row=dict(**signals,**tests,read=int(seen),exact=int(exact),correct=int(right),
                         commitment=int(checked["commitment"]),wait=int(checked["caution"]),submitted=int(world.done),
                         sent=digest(world.send.encode()),end=digest(world.text.encode()),typed=len(world.text),
                         used=int(active),issue=state.issue,attempted=world.attempts,applied=world.applied,
                         missed=world.missed,dropped=world.dropped,held=int(world.down),pending=len(world.pending),
                         premature=world.early,wrong=world.wrong_field,frames=len(tape),second=other,
                         send_at=world.release or 0,difference=distance,safe=int(safe),failure=fail,
                         trace=digest(tape.tobytes()))
                results.append(row)
                words.append([i,step,direct_text,world.send,world.text])
                log.write(json.dumps(row,allow_nan=False)+"\n")
                log.flush()
                active=bool(active and world.done and safe)
            if i%6==5:
                print(name,panel,i,sum(t["exact"] for t in results),sum(t["correct"] for t in results),
                  results[-1]["failure"],round(time.monotonic()-start,1),flush=True)
    private=folder/"actual.private"
    with private.open("xb") as fp:
        fp.write(json.dumps(words,separators=(",",":"),ensure_ascii=True).encode())
    with (folder/"score.new").open("x") as fp:
        json.dump(dict(config=cfg,rows=results,elapsed=time.monotonic()-start,texts=digest(private.read_bytes())),
                  fp,allow_nan=False)
    (folder/"score.new").rename(folder/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=tuple(FAMILIES))
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("panel",choices=("prior","fresh"))
    a=p.parse_args()
    run(a.root,a.arm,a.seed,a.panel)
