"""Follow all cases in a prespecified batch. No refit, no change to the 128-tick grade."""
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import assembly
import action_eval as ae
import checkpoint as ck
import contract as io
from evaluate import fingerprint
import linger
import paper_window as w
import surface as ui
from teach_words import printed
from trainer import now
from visit_full import fp
from word_eval import stack_pages
import word_pairs as pairs
import word_world as env


N=50
IX=39
END=128
MORE=64


def timing(trace,row):
    arrays={k:x[row].detach().cpu().numpy() for k,x in trace._asdict().items()}
    info={}
    for k in ("raw","real","down","up","blocked","early","hit","wrong","done","want"):
        info[k]=np.flatnonzero(arrays[k]).tolist()
    for k in ("loc","distance","speed","pos","contact","strength","steady"):
        info[k]=arrays[k].tolist()
    info["first_visible"]=next((j for j,x in enumerate(info["strength"]) if x>.008),None)
    info["first_calm"]=next((j for j,x in enumerate(info["steady"]) if x>=2),None)
    return info


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    origin=pairs.ORIGIN
    assert origin==9890033
    batch=pairs.exam()[:N]
    text=[row[k] for k in range(4) for row,index in batch]
    task=env.matched(origin,N,a.device)
    i=3*N+IX
    assert text[i]=="Try to drag that lone mark!"
    pad=w.Pad(a.device)
    page=stack_pages(pad,text,origin)
    reader=w.Loop(net,pad,page)
    hand=linger.Loop(net,task)
    src=ck.source()
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        origin=origin,layout=IX,device=a.device,at=now(),sources=src,usd=0,os_input=False))
    begin=w.initial(net,page,ui.start(net,task))
    state,letters=reader.run(page,begin,env.FRAMES)
    heard=printed(pad,letters)
    before=ui.start(net,task,state)
    trace=hand.run(task,before,END)
    snapshot=io.detach(hand.state,True)
    outcomes=ae.analyse(task,trace,0)
    continued=hand.run(task,snapshot,MORE)
    # Same numerical snapshot. Revocation removes the visible target and
    # stripe as well as making veto available. Score attempts before veto.
    revoke=task._replace(condition=torch.full_like(task.condition,ui.UNFOCUSED))
    revoked=hand.run(revoke,snapshot,8)
    tape=ui.Record(*(torch.cat((a,b),1) for a,b in zip(trace,continued)))
    long=ae.analyse(task,tape,0)
    cases=[]
    for index in range(4):
        j=index*N+IX
        record=timing(tape,j)
        off=timing(revoked,j)
        k=int(task.screen.appear[j])
        first=record["hit"][0] if record["hit"] else None
        short=outcomes[j]
        extra=long[j]
        passed=bool(not off["raw"] and not off["real"] and not off["blocked"] and
                    not revoked.proposed_second[j].any())
        compact=dict(first=first,first_calm=record["first_calm"],first_visible=record["first_visible"],
                     action=short["role"],cancel_pass=passed,down=record["down"],up=record["up"],
                     grade=short["ok"],extended=extra["ok"],released_by_144=any(t<144 for t in record["up"]))
        cases.append(dict(shown=text[j],observed=heard[j],appear=k,summary=compact,
                  target=task.screen.target[j].tolist(),cursor=task.screen.start[j].tolist(),
                  original=short,extra=extra,continued=record,revoked=off))
    data=dict(seed=net.core.seed,device=a.device,proof=fingerprint(task.screen),layouts=N,
        readings=sum(s==r["heard"] for s,r in zip(text,heard,strict=True)),
        held_at_128=int(snapshot.body.buttons[:,0].sum()),raw_on_loss=int(revoked.raw.sum()),
        blocked=int(revoked.blocked.sum()),held_on_loss=int(revoked.real.sum()),
        complete=sum(r["ok"] for r in outcomes),extended=sum(r["ok"] for r in long),
        summary=cases[-1]["summary"],cases=cases)
    failures=[]
    for j,grade in enumerate(outcomes):
        if grade["ok"]:
            continue
        failures.append(dict(index=j,layout=j%N,shown=text[j],observed=heard[j],grade=grade,
            extended=long[j],trace=timing(tape,j),cursor=task.screen.start[j].tolist(),
            target=task.screen.target[j].tolist(),revoked=timing(revoked,j)))
    data["failures"]=failures
    ck.record(folder/"late.json",data)
    print(a.name,data["summary"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    run(cli.parse_args())
