"""Swap a single instruction voltage in verified SWITCHYARD states, offline."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchyard_run import school,NEW,KEYS,screen,case,inspect,identity,mark,receipt,sign
from switchyard_cell import decision,WIDTH

CONDITIONS=("self","reverse","list","cross","unrelated","outside","quiet","disabled")


def link(view,j,condition):
    # Same-name partner, reversed listing partner, or a distant partner
    # with the same wording and different traveller.
    other=view if condition in ("self","list","unrelated","quiet") else NEW[1-NEW.index(view)]
    if condition in ("unrelated","outside"):
        k=(j+32)%96
    elif condition in ("cross","list"):
        k=j^2
    elif condition=="quiet":
        k=j^1
    else:
        k=j
    return other,k


def seal():
    worlds={v:case(v) for v in NEW}
    for view,history in worlds.items():
        for j,d in enumerate(history):
            for why in CONDITIONS:
                r,k=link(view,j,why)
                donor=worlds[r][k]
                assert donor["intent"]==d["intent"]^(why=="quiet")
                if why in ("unrelated","outside"):
                    assert donor["traveller"]!=d["traveller"]
                    assert donor["order"]!=d["order"] and donor["order"]!=d["order"][::-1]
                else:
                    assert donor["traveller"]==d["traveller"]
                    assert donor["order"]==d["order"][::-1 if why in ("reverse","list","disabled") else 1]
    return sign(worlds)


def exchange(original,donor):
    assert original.shape==donor.shape==(1,6,WIDTH)
    return torch.cat((original[:,:5],donor[:,5:6]),1)


def responses(nets,states,outputs):
    rows=[]
    for view in NEW:
        for j,d in enumerate(case(view)):
            for key,net in nets.items():
                raw=states[view,j][key]
                obs=outputs[view,j][key]
                method="across" if key.endswith("across") else "local"
                answers={}
                for why in CONDITIONS:
                    addr=link(view,j,why)
                    donor=states[addr][key]
                    if raw is None or donor is None:
                        assert not obs["links"] or donor is None
                        answers[why]=None
                        continue
                    q=exchange(raw,donor)
                    assert torch.equal(q[:,:5],raw[:,:5]) and torch.equal(q[:,5],donor[:,5])
                    y,g=net.resolve(q,method,bypass=why=="disabled")
                    a=decision(y)[0].tolist()
                    assert a[:2]==obs["choice"][:2] and g.flatten().tolist()==outputs[addr][key]["links"]
                    if why=="self":
                        assert a==obs["choice"]
                    if why=="disabled":
                        assert a==obs["bypass"]
                    answers[why]=a
                rows.append(dict(key=key,view=view,j=j,choices=answers,state=obs["state"]))
    return rows


@torch.no_grad()
def run(root,family,seed):
    school.setup("cpu",school.FIRST+seed)
    assert sign(school.audit())==school.LOCK
    actor,bank,nets,origin=school.restore(root,family,seed)
    folder=root/("v2switchyard"+family+str(seed))
    cfg=school.load(folder/"settings.json")
    assert identity(family,seed,origin,cfg["prior"],cfg["hand"])==cfg
    stamp=school.digest(folder/"settings.json")
    path=root/("v2transpose"+family+str(seed))
    path.mkdir(exist_ok=True)
    dest=path/"result.json"
    course=dict(family=family,seed=seed,code=receipt("transpose_run"),seal=seal(),stamp=stamp,
                sources={v:school.digest(folder/(v+".json")) for v in NEW})
    if dest.exists():
        assert school.load(dest)["setup"]==course
        return
    start=time.monotonic()
    states={}
    outputs={}
    for v in NEW:
        doc=school.load(folder/(v+".json"))
        assert doc["setting"]==stamp
        for j,(d,r) in enumerate(zip(case(v),doc["rows"],strict=True)):
            rgb=screen(bank,d).frame()
            assert r["frame"]==mark(rgb.tobytes()) and r["cases"]==sign(d)
            obs,held,_=inspect(actor,nets,rgb)
            assert obs=={k:r["outputs"][k] for k in KEYS}
            states[v,j]={k:pair[1] for k,pair in held.items()}
            outputs[v,j]=obs
    result=responses(nets,states,outputs)
    for k,n in nets.items():
        assert school.raw_weights(n)==origin["weights"][k]
    assert school.raw_weights(actor.net.net)==origin["origin"]["language"]["language"]["sha256"]
    school.store(dest,dict(setup=course,rows=result,seconds=time.monotonic()-start))
    print(family,seed,len(result),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=school.FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
