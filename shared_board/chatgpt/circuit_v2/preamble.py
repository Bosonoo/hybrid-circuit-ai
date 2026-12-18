"""A training-only span completion for the two permission projections.

Only numeric practice events are compared. The deployed local support
module remains exactly the original circuit. The GRU is an offline control.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
from fit_local_order import apply,trace,load,CHALLENGE
from fit_mature import parent_check
from fit_say import cases,Comparator,detail,predictions,stimuli
from local_order import BOUND,BASIS,Continuation,sketch,connection
from origin_school import material
import origin_support
from origin_test import FIXED,grade,ck_plan
from preamble_school import bank,SEED,EXTRA
import say_school
import say_challenge
from trainer import now
from visit_full import fp


NEW={
  "third":"242becbb5d1315b1895cd36cc3e7a9ea9f66a23bb47b632bf8458299d37a2087",
  "mixed":"f390662838151c41f7fa91c82cfe74f429827a8234b22ce2c4e14abd77bb2118",
  "reversal":"31389446fe68ef8d334c31a5811ce9a5076decee4b203f64c5a8c6ba4c00a044",
  "hesitation":"8b9359909d2006093cf388e5927ea495c3581876afa9dc76ff39cd5873f21e65",
  "doubtful":"bd854233696328a1ad6cd80eb09c35f0a57c73c04f3adb49fdc2ddfc6db04279"
}


def examples():
    data=cases()
    data["clash"]=say_challenge.build()
    assert say_school.fingerprint(data["clash"])==CHALLENGE
    expanded,_=material(data)
    assert {k:say_school.fingerprint(v) for k,v in expanded.items()}==FIXED
    data.update(expanded)
    fresh,sizes=bank(data)
    assert {k:say_school.fingerprint(v) for k,v in fresh.items()}==NEW
    data.update(fresh)
    return data,sizes


def openings(z,event,c):
    index=(z.label==c).nonzero()[:,0].tolist()
    units={}
    lines=set()
    for i in index:
        values=event[i,:int(z.length[i])]
        line=[]
        for row in values:
            key=row.contiguous().numpy().tobytes()
            units[key]=row
            line.append(key)
        lines.add(tuple(line))
    choices=defaultdict(set)
    for line in sorted(lines):
        for k in range(1,len(line)):
            if line[k:] in lines:
                choices[line[:k]].add(line[k])
    optional=sorted(x for x,v in choices.items() if len(v)>=2)
    return [torch.stack([units[code] for code in line]) for line in optional]


@torch.no_grad()
def project(train):
    event=sketch(train.drive)
    pairs=connection(F.pad(event[:,:-1],(0,0,1,0)),event)
    applied=torch.arange(pairs.size(1))[None]<train.length[:,None]
    model=Continuation().eval()
    settings=[]
    for c in (1,2):
        original=pairs[applied&(train.label[:,None]==c)]
        onset,info=origin_support.discover(event,train,c,set())
        optional=openings(train,event,c)
        assert len(optional)==info["prefixes"]
        contacts=[original]
        if onset:
            code=torch.stack(onset)
            contacts.append(connection(torch.zeros_like(code),code))
        end=torch.stack([x[-1] for x in optional])
        begin=torch.stack([x[0] for x in optional])
        links=connection(end.repeat_interleave(len(begin),0),begin.repeat(len(end),1))
        contacts.append(links)
        raw=torch.cat(contacts)
        _,s,v=torch.linalg.svd(raw.double(),full_matrices=False)
        rank=int((s>1.e-5).sum())
        assert 0<rank<=BASIS
        model.directions[c-1,:rank].copy_(v[:rank].float())
        settings.append(dict(rank=rank,base=len(original),cross=len(links),n=len(raw),**info))
    return model,settings


def review(scores,loss):
    r=grade(scores,loss)
    g=scores["third"]
    long=all(g[k]>=.90*g[k+"_n"] for k in ("change","keep"))
    negatives=sum(scores[k]["release"] for k in EXTRA)
    return dict(**r,third=long,negative=negatives,
             qualified=r["eligible"] and long and negatives==0)


def cmp(z,raw,prior,new):
    return dict(right=int((new==z.label).sum()),lost=int(((prior==z.label)&(new!=z.label)).sum()),
          gained=int(((prior!=z.label)&(new==z.label)).sum()),
          low=int(((z.label==1)|(z.label==2)).logical_and(raw==4).sum()),
          withheld=int(((z.label==raw)&(raw!=new)).sum()),
          changed=int((prior!=new).sum()))


def parents(item):
    ref=parent_check(item,"order_support.json")
    parent,d=assembly.load(item,"cpu")
    seed=parent.core.seed
    assert d["config"]["stage"]=="rehearse_deliberate"
    peer=Comparator().eval()
    assert fp(ref["compared"])==ref["control"]
    gru=load(peer,ref["compared"],seed,ref["digest"],"gru")
    assert gru["plan"]==ck_plan(ref)
    return parent,peer,ref


@torch.no_grad()
def run(a):
    parent,gru,ref=parents(a.checkpoint)
    data,sizes=examples()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=parent.core.seed,checkpoint=a.checkpoint,source=fp(a.checkpoint),
          control=ref["compared"],plan=ck_plan(ref),at=now(),inputs=NEW,populations=sizes,
          origin=SEED,privileged=True,os_input=False,device="cpu",usd=0,updates=0,bound=BOUND)
    ck.record(folder/"settings.json",dict(**info,sources=ck.source()))
    sets=stimuli(parent,data)
    previous,_=origin_support.solve(sets["train"])
    expanded,settings=project(sets["train"])
    variants=dict(original=parent.joined,origin=previous,cross=expanded)
    scores={}
    gates={}
    changes={}
    for kind,model in (("circuit",parent.sentence),("gru",gru)):
        rows={k:{} for k in (*variants,"raw")}
        differences={k:{} for k in rows}
        for tag,z in sets.items():
            x,p=predictions(model,z)
            predictions_by_name={k:apply(x,trace(v,z)) for k,v in variants.items()}
            predictions_by_name["raw"]=x
            control=predictions_by_name["original"]
            for name,label in predictions_by_name.items():
                assert ((label==x)|(label==4)).all()
                marks=detail(data[tag],z,label,p)
                if name=="original" and tag in ref["scores"][kind+"_order"]:
                    assert marks==ref["scores"][kind+"_order"][tag]
                rows[name][tag]=marks
                differences[name][tag]=cmp(z,x,control,label)
        for name,item in rows.items():
            tag=kind+"_"+name
            changes[tag]=differences[name]
            loss=sum(y["lost"] for y in changes[tag].values())
            scores[tag]=item
            gates[tag]=review(item,loss)
            print(tag,[item[g]["complete"] for g in ("combine","double","third")],gates[tag],flush=True)
    ck.record(folder/"preamble.json",dict(**info,settings=settings,scores=scores,
              changes=changes,gates=gates))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
