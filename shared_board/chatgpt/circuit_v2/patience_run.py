"""Physical PATIENCE and its separate unactuated counterfactuals."""
from pathlib import Path
import sys
import json
import time

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas
from nickname_run import (see,capture,Response,history,mark,src,code,verified,save,stamp,
                         BLANK,SHINE,LIMIT,Ask,truth)
from nickname_world import legend,STAGES
from nickname_cell import answer
from tableau_cell import line,letters
from patience_cell import Adaptive,incident,relax,commit,N
from patience_world import SEED,make,seal

PENALTY=.015
GRID=range(151)


def rates():
    return {**src(),**{k:mark(Path(__file__).with_name(k+".py").read_bytes())
                      for k in ("patience_world","patience_run","patience_cell")}}


def tag(form,i):
    assert form in ("PD4","GP4") and i in (1,2,3)
    return form.lower()+str(i)


def chosen(row,threshold):
    return next((k for k,v in enumerate(row["residual"],1) if v<=threshold),N)


def curve(rows):
    grid=[]
    for j in GRID:
        choices=[chosen(r,j/100) for r in rows]
        correct=sum(r["hits"][c-1] for r,c in zip(rows,choices,strict=True))
        work=sum(choices)
        wrong=len(rows)*5-correct
        grid.append(dict(setting=j,wrong=wrong,steps=work,objective=(wrong+PENALTY*work)/len(rows)))
    return grid


def optimum(grid):
    # Compare integer milli-costs to break exact ties reproducibly.
    return min(grid,key=lambda r:(1000*r["wrong"]+round(1000*PENALTY)*r["steps"],r["setting"]))


def observations(actor,abc,d,phase,xy,answers):
    inputs=[]
    for j,t in enumerate(d["asks"]):
        if answers:
            r=answers[j]
            xy=r["start_x"],r["start_y"]
        rgb=Ask(abc,d,t,xy).frame()
        if answers:
            assert mark(rgb.tobytes())==r["frame"]
        x=letters(line(actor.w,rgb,68))
        assert x is not None
        inputs.append(torch.from_numpy(x[None]))
    return inputs


def sequence(actor,s,inputs):
    readings=[]
    for x in inputs:
        s,raw=answer(actor.core,s,x,actor.n)
        readings.append(raw[0].argmax(-1).numpy().astype(np.int16)+65)
    return s,readings


def diagnostic(actor,abc,d,record=None):
    # Revisit the observations in a separate copy after the actuation log
    # is final. The alternative budgets and answers never enter the policy.
    s,movie,_,_=capture(actor,abc,d,"original")
    assert movie["still"] and not movie["repeated"]
    start=Response(abc,d,0)
    xy=(start.x,start.y)
    s,initial,_=see(actor,s,abc,d,"first",xy)
    assert initial["commits"]==[2]
    previous=record["answers"][:5] if record else None
    prefix=observations(actor,abc,d,"first",xy,previous)
    role,first=sequence(actor,s.role,prefix)
    if previous:
        assert all(r["planned"]==mark(x.tobytes()) for x,r in zip(first,previous,strict=True))
        xy=previous[-1]["end_x"],previous[-1]["end_y"]
    rows=[]
    for p,phase in enumerate(STAGES[1:],1):
        rgb=legend(abc,d,phase,xy)
        if record:
            assert mark(rgb.tobytes())==record["cards"][p]["receipt"]
        before,x,y=incident(actor,role,rgb)
        replies=record["answers"][5*p:5*p+5] if record else None
        inputs=observations(actor,abc,d,phase,xy,replies)
        aims=[code(truth(d,phase,t)) for t in d["asks"]]
        row=dict(scene=stamp(d),label=d["label"],group=d["group"],phase=phase,residual=[],hits=[],
                 preserved=[],hashes=[],answers=[])
        for k,a,err in relax(before[0],x,y):
            changed=commit(role,actor.n,before,a)
            _,ids=sequence(actor,changed,inputs)
            right=[int(np.array_equal(a,b)) for a,b in zip(aims,ids,strict=True)]
            row["residual"].append(err)
            row["hits"].append(sum(right))
            row["preserved"].append(right[d["asks"].index(4)])
            row["hashes"].append(mark(np.stack(ids).tobytes()))
            row["answers"].append([mark(u.tobytes()) for u in ids])
        if replies:
            c=chosen(row,actor.threshold)
            row["chosen"]=c
            assert row["answers"][c-1]==[r["planned"] for r in replies]
            assert row["hits"][c-1]==sum(r["intent"] for r in replies)
        del row["answers"]
        rows.append(row)
    return rows


def fit(actor,abc,plan,path):
    if path.exists():
        old=json.loads(path.read_bytes())
        assert old["digest"]==stamp(plan)
        assert curve(old["rows"])==old["grid"] and optimum(old["grid"])==old["best"]
        return old
    t0=time.perf_counter()
    rows=[]
    for d in make()["train"]:
        rows.extend(diagnostic(actor,abc,d))
    grid=curve(rows)
    best=optimum(grid)
    data=dict(digest=stamp(plan),rows=rows,grid=grid,best=best,seconds=time.perf_counter()-t0)
    save(path,data)
    return data


@torch.inference_mode()
def run(root,form,i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    key=tag(form,i)
    folder=root/("v2patience"+key)
    folder.mkdir(exist_ok=True)
    model,origin=verified(root,form,i,"paired")
    actor=Adaptive(root,form,i,model,0.)
    abc,alphabet=atlas(root)
    assert alphabet==origin["alphabet"] and actor.proof["sight"]==origin["lens"]
    plan=dict(seed=i,form=form,tag=key,source=rates(),world=seal(),alphabet=alphabet,
              origin=origin["sha256"],hand=actor.proof,initial=4,limit=LIMIT,blank=BLANK,shine=SHINE,
              generator=SEED,maximum=N,cost=PENALTY,grid=[0,150,1],scale=100)
    path=folder/"settings.json"
    if path.exists():
        assert plan==json.loads(path.read_bytes())
    else:
        save(path,plan)
    record=fit(actor,abc,plan,folder/"fit.json")
    actor.threshold=record["best"]["setting"]/100
    print("calibrated",key,record["best"],flush=True)
    total=[]
    for d in make()["test"]:
        name=d["label"]+str(d["group"])
        dest=folder/(name+".json")
        if dest.exists():
            data=json.loads(dest.read_bytes())
            assert data["scene"]==stamp(d) and data["config"]==stamp(record)
            total.append(data["passed"])
            continue
        t0=time.perf_counter()
        raw,tapes=history(actor,abc,d)
        t1=time.perf_counter()
        controls=diagnostic(actor,abc,d,raw)
        f=folder/(name+".npz")
        if f.exists():
            with np.load(f,allow_pickle=False) as old:
                assert set(old.files)==set(tapes) and all(np.array_equal(old[k],v) for k,v in tapes.items())
        else:
            with f.open("xb") as g:
                np.savez_compressed(g,**tapes)
        raw.update(trace=mark(f.read_bytes()),time=t1-t0,analysis=time.perf_counter()-t1,
                   controls=controls,config=stamp(record))
        total.append(raw["passed"])
        save(dest,raw)
        print(key,name,[r["chosen"] for r in controls],sum(r["passed"] for r in raw["answers"]),
              round(t1-t0,2),flush=True)
    final=folder/"end.json"
    if not final.exists():
        save(final,dict(config=stamp(record),complete=total))
    assert json.loads(final.read_bytes())==dict(config=stamp(record),complete=total)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
