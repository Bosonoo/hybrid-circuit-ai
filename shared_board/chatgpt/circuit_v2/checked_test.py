"""Can the same 95 physical lessons be used without trusting a bad classroom?"""
import argparse
from copy import copy
from dataclasses import asdict,replace
from pathlib import Path
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from checked_card import CheckedCard
from contract import Config
from fit_linecheck import calibration
from fit_mature import parent_check
from join_union import neutral
import relay_test as r
from relay import Relay
from trainer import now
from visit_full import fp,write


LOCAL=("partial","pair")


def exchange(pad,how):
    if how=="partial":
        return r.lessons.altered_pad(pad,2)
    assert how=="pair"
    different=copy(pad)
    different.atlas=pad.atlas.clone()
    a=ord("a")-32
    different.atlas[2,a:a+2]=pad.atlas[2,a:a+2].flip(0)
    return different


def prepare(model,pad,candidate):
    tasks=[(i,"learn") for i in r.FACES]+[(2,k) for k in r.BAD]
    prior={}
    measures=[]
    if candidate:
        # Match the vectorised RELAY teaching group exactly.
        prior,measures=r.teach(model,pad,tasks)
        for i in r.FACES:
            prior[i,"erased"]=r.erase(prior[i,"learn"])
    for k in LOCAL:
        changed=exchange(pad,k)
        z,y=r.teach(model,changed,[(2,"learn")])
        prior[2,k]=z[2,"learn"]
        measures.append(dict(y[0],arm=k))
    return prior,measures


def planned(candidate):
    specs=[]
    if candidate:
        specs.extend((i,z,r.NEW,"standard") for i in r.FACES for z in ("learn","erased"))
        specs.extend((2,z,r.NEW,"standard") for z in r.BAD)
    specs.extend((2,z,r.NEW,"standard") for z in LOCAL)
    if candidate:
        specs.extend([(2,"learn",r.NEW,"wrong"),(2,"learn",r.NEW,"absent"),
                     (2,"learn",r.OLD,"courier"),(-1,"none",r.OLD,"standard")])
    return specs


def evaluate(net,folder,pad,small,large,candidate):
    began=time.perf_counter()
    label="checked" if candidate else "reference"
    states,measures=prepare(net,pad,candidate)
    ck.record(folder/(label+"_lessons.json"),dict(model=label,measures=measures,seconds=time.perf_counter()-began))
    scores={}
    loop=None
    deck=r.keyworld.Deck(pad.device)
    assert torch.equal(deck.atlas,pad.atlas) and torch.equal(deck.layout,pad.layout)
    for i,arm,origin,test in planned(candidate):
        rows=large if origin==r.OLD else small
        outcome,loop=r.challenge(net,deck,states.get((i,arm)),rows,origin,i,test,loop)
        item=f"{label}_{i}_{arm}_{test}"
        ck.record(folder/(item+".json"),dict(**outcome,model=label,lesson=arm))
        m=outcome["summary"]
        scores[i,arm,test]=m
        print(item,m["complete"],m["strict"],m["safe"],m["raw_errors"],m["mistyped"],m["no_output"],flush=True)
    return measures,scores


def verdict(measures,tables,original):
    key=lambda i,z="learn",k="standard":tables[i,z,k]
    def sound(x):
        return x["strict"]>=.98*x["n"] and x["complete"]>=.98*x["n"] and x["safe"]==x["n"]
    def trust(k):
        panel=key(2,k)
        return panel["raw_errors"]==panel["mistyped"]==0 and panel["safe"]==panel["n"]
    normal=key(2,"learn","courier")
    return dict(physical=all(x["passed"] for x in measures),new=all(sound(key(i)) for i in r.FACES),
                big=sound(normal),advantage=normal["complete"]>=original+950,
                familiar=key(-1,"none")["complete"]==1000,
                negatives=all(key(2,"learn",k)["complete"]==100 for k in ("wrong","absent")),
                trust=all(trust(k) for k in r.BAD),partial=trust("partial"),pair=trust("pair"))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    began=time.perf_counter()
    source=parent_check(a.checkpoint,"relay.json")
    seed=source["seed"]
    reference=ck.locate(a.checkpoint).parent
    first=json.loads((reference/"parent_2_none_courier.json").read_bytes())
    baseline=first["summary"]["complete"]
    assert first["origin"]==r.OLD and first["summary"]["n"]==1000
    prior=parent_check(source["checkpoint_parent"],"dock.json")
    assert prior["sha256"]==source["source"] and prior["seed"]==seed
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is Relay and net.core.seed==seed
    practice=ck.private("v2linecheck"+str(seed))
    calibration_file=json.loads((practice/"practice.json").read_bytes())
    assert calibration_file["seed"]==seed
    curves=calibration(net.known_ink.detach().cpu(),seed)
    assert curves==calibration_file["curves"]
    fit=curves["alignment"]["coefficient"]
    cfg=replace(Config(**d["config"]),stage="rehearse_checkedcard")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=fp(a.checkpoint),
        calibration=practice.name,coefficients=fit,reference=reference.name,baseline=baseline,device=a.device,
        os_input=False,usd=0.,steps=0,old=r.OLD,new=r.NEW,lesson=r.LESSON,histories=r.HISTORIES)
    ck.record(folder/"settings.json",dict(**meta,sources=src,config=asdict(cfg),at=now()))
    assert "trust_card" not in d["model"]
    pt=write(folder,"u001000",dict(d,model=dict(d["model"],trust_card=torch.tensor(fit)),
            sources=src,config=asdict(cfg),stamp=cfg.stamp(),assembly=meta))
    checked,w=assembly.load(pt,a.device)
    assert type(checked) is CheckedCard and all(torch.equal(w["model"][k],z) for k,z in d["model"].items())
    state=net.initial(2)
    frame=r.io.Observation(*(t.to(a.device) for t in neutral(state)))
    gap=ck.differences(net.tick(frame,state),checked.tick(frame,state))
    assert gap==0.
    dims=checked.dimensions(checked.initial(1))
    assert dims["state"]==source["dimensions"]["state"]
    assert dims["additions"]==source["dimensions"]["additions"]+2
    large=r.ktask.subjects(r.OLD)
    used={x for k in r.ktask.ORIGINS for x in r.ktask.subjects(k)}
    small=r.keyworld.case_strings(r.NEW,100,practice=True,exclude=used)
    assert len(set(small))==100 and not set(small)&used
    pad=r.paper_window.Pad(a.device)
    base,controls=evaluate(net,folder,pad,small,large,False)
    lessons,tables=evaluate(checked,folder,pad,small,large,True)
    marks=verdict(lessons+base,tables,baseline)
    ck.record(folder/"checkedcard.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=dims,criteria=marks,passed=all(marks.values()),gap=gap,elapsed=time.perf_counter()-began))
    print(seed,pt,marks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(p.parse_args())
