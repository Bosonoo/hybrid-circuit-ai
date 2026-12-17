"""An uninterrupted history with direct legacy rehearsal and real simulated actions.

Only the examiner generates commands and knows expected answers.
The body and full live circuit are passed unchanged through each switch.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import assembly
import action_eval as ae
import checkpoint as ck
import contract as io
import evaluate
import runtime
import surface as s
import visits
from interleave import transform
import world
import numpy as np
import torch


LESSONS=[(s.POINT,s.NORMAL),(s.SINGLE,s.NORMAL),(s.DOUBLE,s.NORMAL),(s.DRAG,s.NORMAL),
         (s.DRAG,s.ABORT),(s.SINGLE,s.PREVIEW),(s.DRAG,s.TWINS),(s.DOUBLE,s.STALE)]


def matched(seed,order,j,device):
    task=s.make(seed+10*j,[LESSONS[x] for x in order[:,j]],device,"dev")
    return transform(task,lambda t:torch.cat((t,t)))


@torch.no_grad()
def run(net,device,origin,loop_cls=ae.Loop):
    n=64
    rng=np.random.default_rng(origin+20413)
    order=np.stack([rng.permutation(8) for _ in range(n)])
    quiet=world.make(origin+1103,[world.EMPTY]*n,device,"dev")
    quiet=transform(quiet,lambda t:torch.cat((t,t)))
    initial=[visits.COLOURS[(i%64)%10] for i in range(128)]
    last=[visits.COLOURS[((i%64)+(3 if i<64 else 7))%10] for i in range(128)]
    ctx=runtime.first(net,quiet)
    ctx,told,m1,d1=visits.utter(net,ctx,quiet,[f"My favourite colour is {x}." for x in initial])
    ctx,corrected,m2,d2=visits.utter(net,ctx,quiet,[f"No, my favourite colour is {x}." for x in last])
    body_before=ctx.body
    decisions=[]
    ids=[]
    runner=None
    state=ctx
    for j in range(8):
        task=matched(origin,order,j,device)
        ids.append(evaluate.fingerprint(task.screen))
        if runner is None:
            runner=loop_cls(net,task)
        start=s.start(net,task,state)
        trace=runner.run(task,start,128)
        state=io.detach(runner.state,True)
        table=ae.analyse(task,trace,0)
        for i,row in enumerate(table):
            row.update(sequence=j,command=int(order[i%64,j]),origin=origin,
                    rating="point" if row["role"]=="point" else row["group"],
                    initial_pressed=bool(start.body.buttons[i,0]))
        decisions.append(table)
    ctx=runtime.Context(state.live,state.body,world.begin(state.body),ctx.tick+1024)
    erased=net.initial(128)
    swap=ctx.live._replace(charges=transform(ctx.live.charges,lambda t:t.roll(64,0)),
            contact=transform(ctx.live.contact,lambda t:t.roll(64,0)))
    blank=ctx.live._replace(charges=erased.charges,contact=erased.contact)
    questions=["What is my favourite colour?"]*128
    _,answer,m3,d3=visits.utter(net,ctx,quiet,questions)
    _,exchanged,_,_=visits.utter(net,ctx._replace(live=swap),quiet,questions)
    _,cleared,_,_=visits.utter(net,ctx._replace(live=blank),quiet,questions)
    expected=[f"Your favourite colour is {x}." for x in last]
    output=[]
    for i in range(128):
        record=[z[i] for z in decisions]
        remember=answer[i]==expected[i]
        learned=told[i]==f"Okay, your favourite colour is {initial[i]}."
        revised=corrected[i]==f"Okay, your favourite colour is {last[i]}."
        extra=int(m1[i]+m2[i]+m3[i]+d1[i]+d2[i]+d3[i])
        ok=not extra and remember and learned and revised and all(z["ok"] for z in record)
        fail=next((f"{z['sequence']}-{z['rating']}-{z['first_failure']}" for z in record if not z["ok"]),None)
        output.append(dict(index=i,order=order[i%n].tolist(),colour=last[i],told=learned,
             corrected=revised,recall=remember,answer=answer[i],swapped=exchanged[i]==expected[i-64],
             erased=cleared[i]=="I don't know.",clean_language=extra==0,complete=ok,
             first_failed_action=fail,steps=record,previous_device=int(body_before.buttons[i].sum())))
    all_rows=[r for ds in decisions for r in ds]
    counts=ae.summarize(all_rows)
    passes={k:evaluate.tally([r[k] for r in output]) for k in
           ("told","corrected","recall","clean_language","swapped","erased","complete")}
    passes["pairs"]=evaluate.tally([a["complete"] and b["complete"] for a,b in zip(output[:64],output[64:])])
    passes["actions"]=counts
    passes["pass"]=bool(counts["screen"] and passes["complete"]["pct"]>=90. and passes["clean_language"]["ok"]==128)
    return dict(origin=origin,unique_orders=len(set(map(tuple,order))),scene_ids=ids,
             summary=passes,rows=output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--origins",nargs="+",type=int,default=[4700031,4790031])
    a=p.parse_args()
    net,d=assembly.load(a.checkpoint,a.device)
    directory=ck.private(a.name)
    directory.mkdir(exist_ok=False)
    ck.record(directory/"settings.json",dict(seed=net.core.seed,parent=ck.reference(ck.locate(a.checkpoint)),
         sources=ck.source(),origins=a.origins,legacy_characters=True,os_input=False))
    for key in a.origins:
        z=run(net,a.device,key)
        ck.record(directory/f"history_{key}.json",z)
        print(key,z["summary"],flush=True)
