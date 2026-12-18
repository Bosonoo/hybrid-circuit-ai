"""Does visual key-effect practice transfer to the trained key hand?

Only simulated physical events. No access to an owner's input devices.
The four states per classroom are reused across matched continuations.
"""
import argparse
from dataclasses import asdict,replace
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import assembly
import checkpoint as ck
import contract as io
import echo_world as echo
from fit_mature import parent_check
from join_union import neutral
import keyworld
import ktask
import paper_window
from relay import Relay
from repeat_light import take,concatenate
from seam import Dock
from trainer import now
import type_study as lessons
from visit_full import fp,write


FACES=(2,3,4,5)
HISTORIES=4
LESSON=20331113
NEW=20351207
OLD=5620019
BATCH=100
BAD=("sham","stale","shuffled")


def contacts(z):
    return torch.cat((z.recent.flatten(1),z.extra_ink.flatten(1)),1)


def erase(before):
    z=before.live
    live=z._replace(recent=torch.zeros_like(z.recent),extra_ink=torch.zeros_like(z.extra_ink))
    return before._replace(live=live)


def teach(net,pad,curriculum):
    # These lessons share a vectorised tick. No student can read another's observations.
    tasks=[lessons.content(pad,LESSON+31*face,face,arm,HISTORIES) for face,arm in curriculum]
    lesson=concatenate(tasks)
    bench=echo.Bench(net,pad,lessons.sheets(lesson)[0])
    result,log=lessons.run(bench,lesson)
    prior={}
    measures=[]
    for k,(case,task) in enumerate(zip(curriculum,tasks,strict=True)):
        ids=slice(k*HISTORIES,(k+1)*HISTORIES)
        before=take(result,ids)
        prior[case]=before
        stats=lessons.examine(net,pad,task,before,log[ids])
        measures.append(dict(face=case[0],arm=case[1],**stats))
    return prior,measures


def histories(device,old,offset):
    if old is None:
        return None
    return take(old,(torch.arange(BATCH,device=device)+offset)%HISTORIES)


def challenge(net,pad,prior,rows,origin,face,test,loop):
    start=time.perf_counter()
    cases=[]
    drift=0.
    wire=hashlib.sha256()
    keys=hashlib.sha256()
    for j in range(0,len(rows),BATCH):
        task=keyworld.make(rows[j:j+BATCH],origin,test,pad.device,j)
        if face>=2:
            task=task._replace(font=torch.full_like(task.font,face))
        for arr in task:
            wire.update(arr.cpu().numpy().tobytes())
        before=histories(pad.device,prior,j)
        beginning=keyworld.start(net,task,before)
        if before is not None:
            assert before.live is beginning.live and before.body is beginning.body
        if loop is None:
            loop=keyworld.Loop(net,pad,task)
        trace,_=loop.run(task,beginning,steps=16 if test in ("wrong","absent") else 128)
        keys.update(trace.cpu().numpy().tobytes())
        data=ktask.score(task,loop.state,trace,j)
        for item in data:
            item["branch"]=item["index"]%HISTORIES if prior is not None else None
        cases.extend(data)
        gap=(contacts(loop.state.live)-contacts(beginning.live)).abs().amax()
        drift=max(drift,float(gap))
    return dict(origin=origin,face=face,kind=test,seconds=time.perf_counter()-start,
        subject_hash=hashlib.sha256(b"\xff".join(rows)).hexdigest(),images=wire.hexdigest(),
        trace=keys.hexdigest(),gap=drift,summary=ktask.digest(cases),rows=cases),loop


def series(net,pad,model,folder,small,large):
    curriculum=[(i,"learn") for i in FACES]
    if model!="parent":
        curriculum.extend((2,k) for k in BAD)
    start=time.perf_counter()
    prior,measures=teach(net,pad,curriculum)
    seconds=time.perf_counter()-start
    ck.record(folder/(model+"_lessons.json"),dict(model=model,measures=measures,seconds=seconds))
    print(model,"typed,correct effects",[(r["face"],r["arm"],r["typed"],r["stored"]) for r in measures],flush=True)
    for i in FACES:
        prior[i,"erased"]=erase(prior[i,"learn"])
    deck=keyworld.Deck(pad.device)
    assert torch.equal(deck.atlas,pad.atlas) and torch.equal(deck.layout,pad.layout)
    panels=[]
    if model=="parent":
        panels.extend((face,"learn",NEW,"standard") for face in FACES)
        panels.append((2,"none",OLD,"courier"))
    else:
        panels.extend((face,arm,NEW,"standard") for face in FACES for arm in ("learn","erased"))
        panels.extend((2,arm,NEW,"standard") for arm in BAD)
        panels.extend([(2,"learn",NEW,"wrong"),(2,"learn",NEW,"absent"),
                       (2,"learn",OLD,"courier"),(-1,"none",OLD,"standard")])
    loop=None
    scores={}
    for face,arm,origin,test in panels:
        words=small if origin==NEW else large
        result,loop=challenge(net,deck,prior.get((face,arm)),words,origin,face,test,loop)
        label=f"{model}_{face}_{arm}_{test}"
        ck.record(folder/(label+".json"),dict(**result,model=model,lesson=arm))
        m=result["summary"]
        scores[(face,arm,test)]=m
        print(label,m["complete"],m["safe"],m["raw_errors"],m["moved"],result["gap"],flush=True)
    return measures,scores


def verdict(p,c):
    source,baseline=p
    lessons,panels=c
    def reaches(m):
        return m["strict"]>=.98*m["n"] and m["complete"]>=.98*m["n"] and m["safe"]==m["n"]
    changed=panels[2,"learn","courier"]
    benefit=changed["complete"]-baseline[2,"none","courier"]["complete"]
    return dict(physical=all(row["passed"] for row in lessons+source if row["arm"]=="learn"),
        new=all(reaches(panels[i,"learn","standard"]) for i in FACES),
        advantage=benefit>=950,big=reaches(changed),
        familiar=panels[-1,"none","standard"]["complete"]==1000,
        negatives=all(panels[2,"learn",k]["complete"]==100 for k in ("wrong","absent")),
        trust=all(panels[2,k,"standard"]["raw_errors"]==0 and
                  panels[2,k,"standard"]["safe"]==100 for k in BAD))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    original,d=assembly.load(a.checkpoint,a.device)
    info=parent_check(a.checkpoint,"dock.json")
    seed=original.core.seed
    assert type(original) is Dock and info["verified"] and seed==info["seed"]
    large=ktask.subjects(OLD)
    used={v for k in ktask.ORIGINS for v in ktask.subjects(k)}
    small=keyworld.case_strings(NEW,100,practice=True,exclude=used)
    assert not set(small)&used
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_relay")
    meta=dict(seed=seed,checkpoint_parent=a.checkpoint,stage=cfg.stage,source=info["sha256"],device=a.device,
        steps=0,usd=0.,os_input=False,old=OLD,new=NEW,faces=FACES,histories=HISTORIES,lesson=LESSON)
    source=ck.source()
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=source,config=asdict(cfg)))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=source,assembly=meta))
    revised,data=assembly.load(pt,a.device)
    assert type(revised) is Relay and all(torch.equal(v,data["model"][k]) for k,v in d["model"].items())
    st=original.initial(2)
    obs=io.Observation(*(t.to(a.device) for t in neutral(st)))
    assert ck.differences(revised.tick(obs,st),original.tick(obs,st))==0.
    dims=revised.dimensions(revised.initial(1))
    assert dims==original.dimensions(original.initial(1))
    pad=paper_window.Pad(a.device)
    began=time.perf_counter()
    p=series(original,pad,"parent",folder,small,large)
    c=series(revised,pad,"relay",folder,small,large)
    scores=verdict(p,c)
    ck.record(folder/"relay.json",dict(**meta,checkpoint=pt,sha256=fp(pt),dimensions=dims,
        verified=True,criteria=scores,passed=all(scores.values()),elapsed=time.perf_counter()-began))
    print(seed,pt,scores,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--name",required=True)
    run(parser.parse_args())
