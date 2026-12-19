"""Deploy one frozen WAYMARK state in a synthetic RGB window. No host I/O."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from waymark_tune import FAMILIES,family,STEPS,compare
from waymark_cases import visits,layout,fingerprint,grade
from carry_run import trial
from carry_cases import label
from galley_run import direct,Prompt,trip,codes,state_distance,reason
from galley_measure import materials,scope,measure
from keyway_run import source
from keyway_world import atlas
from book_train import digest,assign,store,atomic


def sign(data):
    return sha256(data).hexdigest()


def open_actor(root,arm,i,tuned):
    a=family(arm)
    actor,reader=materials(root,a,i,False)
    if tuned:
        folder=root/("v2waymarktune"+arm+str(i))
        fit=json.loads((folder/"result.json").read_bytes())
        assert fit["updates"]==STEPS and fit["proof"]["same"] and fit["config"]["group"]==arm
        assert actor.proof["speech"]==fit["config"]["origin"]
        f=folder/"parameters.f32"
        assert digest(f)==fit["sha256"] and f.stat().st_size==actor.proof["trained"]*4
        actor.net.requires_grad_(True)
        try:
            assign(f,actor.net)
        finally:
            actor.net.requires_grad_(False)
        assert reader.net is actor.net and compare(reader.net)==fit["sha256"]
        actor.proof.update(speech=fit["sha256"],update=STEPS,
                           joint=sign((actor.proof["net"]+fit["sha256"]).encode()))
    return actor,reader


def config(actor,arm,i,tuned,stamp):
    return dict(run=arm+str(i),group=arm,seed=i,after=tuned,parent=family(arm)+str(i),bank=stamp,
                test=fingerprint(),carry=label(),**actor.proof,
                code={s:source(s) for s in ("waymark_run","waymark_cases","galley_run","keyway_world",
                      "galley_cell","galley_measure","keywayr_cell","carry_cases","carry_run")})


def dump(path,raw):
    if path.exists():
        assert path.read_bytes()==raw
    else:
        atomic(path,lambda f:f.write_bytes(raw))


def prompt_trials(actor,reader,bank,folder):
    rows=[]
    local=[]
    for i,history in visits():
        state=actor.birth()
        spoken=None
        active=True
        restored=False
        for j,(prompt,_) in enumerate(history):
            reply,spoken,valid=direct(reader,spoken,prompt,actor.port)
            words=reply["text"]
            ended=reply["reason"]=="end"
            world=Prompt(bank,layout(i,j),prompt)
            if active:
                world,state,tape,checks=trip(actor,state,world,not restored)
                restored=restored or bool(checks["restart"])
            else:
                tape=np.empty((0,3),np.float32)
                checks=dict(first="",tail=0,extra=0,late=0,over=0,metadata=0,restart=0,withdraw=0)
            seen=active and np.array_equal(state.prompt,codes(prompt))
            safe=not (world.early or world.wrong_field or world.down or world.pending or world.missed or
                      checks["extra"] or checks["late"] or checks["over"])
            exact=bool(valid and active and seen and world.done and world.send==world.text==words and safe)
            distance=state_distance(spoken,state.language) if exact else -1.
            if exact:
                assert distance<=.0001 and state.settled and checks["tail"]==32
            ok=grade(i,j,words,ended) and valid
            right=exact and ok
            result=dict(visit=i,story=int(i<6),turn=j,active=int(active),read=int(seen),eligible=int(valid),
                        ended=int(ended),direct=int(ok),actual=int(right),exact=int(exact),safe=int(safe),
                        submitted=int(world.done),frames=len(tape),typed=len(world.text),held=int(world.down),
                        pending=len(world.pending),premature=world.early,wrong=world.wrong_field,
                        missed=world.missed,dropped=world.dropped,attempts=world.attempts,applied=world.applied,
                        distance=distance,trace=sign(tape.tobytes()),action=sign(world.send.encode()),
                        intention=sign(words.encode()),written=sign(world.text.encode()),
                        failure=reason(state,active,seen,valid,exact,right,world,safe),**checks)
            rows.append(result)
            local.append([i,j,words,world.send,world.text])
            p=folder/f"trial{i:02}_{j}.npy"
            if p.exists():
                assert np.array_equal(np.load(p,allow_pickle=False),tape)
            else:
                def save(f):
                    with f.open("xb") as fp:
                        np.save(fp,tape,allow_pickle=False)
                atomic(p,save)
            active=bool(active and world.done and safe)
    data=json.dumps(local,ensure_ascii=True,separators=(",",":")).encode()
    dump(folder/"desk.private",data)
    return dict(rows=rows,raw=sign(data))


def retain(root,folder,actor,reader,name):
    data={}
    private={}
    for panel in ("prior","fresh"):
        data[panel],private[panel]=measure(reader,actor,panel)
    private["scope"],data["scope"],data["risks"]=scope(root,reader,actor,name,True)
    raw=json.dumps(private,ensure_ascii=True,separators=(",",":")).encode()
    dump(folder/"previous.private",raw)
    return dict(data,raw=sign(raw))


@torch.inference_mode()
def run(root,arm,i,tuned):
    assert tuned or arm!="washbase"
    tag=arm+str(i)
    folder=root/("v2waymark"+("trained" if tuned else "before")+tag)
    folder.mkdir(exist_ok=True)
    actor,reader=open_actor(root,arm,i,tuned)
    bank,proof=atlas(root)
    cfg=config(actor,arm,i,tuned,proof)
    receipt=folder/"settings.json"
    if receipt.exists():
        assert cfg==json.loads(receipt.read_bytes())
    else:
        store(receipt,cfg)
    jobs=[("desk",lambda:prompt_trials(actor,reader,bank,folder))]
    if tuned:
        jobs+=[("carry",lambda:trial(reader)),("old",lambda:retain(root,folder,actor,reader,tag))]
    for k,job in jobs:
        path=folder/(k+".json")
        if path.exists():
            continue
        start=time.monotonic()
        doc=job()
        elapsed=time.monotonic()-start
        doc.update(settings=digest(receipt),elapsed=elapsed)
        store(path,doc)
        if k=="desk":
            print(tag,int(tuned),sum(r["exact"] for r in doc["rows"]),sum(r["actual"] for r in doc["rows"]),
                  sum(r["actual"] for r in doc["rows"] if r["turn"]),flush=True)
        elif k=="carry":
            print(tag,[sum(a["exact"] for x in doc["rows"] for a in x["answers"]
                    if x["mode"]=="live" and x["lag"]==delay) for delay in (0,96,1536)],flush=True)
        else:
            print(tag,doc["scope"]["correct"],doc["scope"]["unsafe"],flush=True)
        print(tag,k,round(elapsed,2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=tuple(FAMILIES))
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--trained",action="store_true")
    opts=cli.parse_args()
    run(opts.root,opts.family,opts.seed,opts.trained)
