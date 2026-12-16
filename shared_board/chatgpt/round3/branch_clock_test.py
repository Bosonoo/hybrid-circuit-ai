"""R3XC. Feed six already-trained models the same clock-independent events."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from branch_clock import Clock,SCHEDULE,LAWS,sample,selftest
from overlap_rails import factory
from overlap_test import Dialogue,TEXT,exam,OUT,checksum,save
from overlap_train import TAGS

N=64
SALTS=(709781,953747)
SITE=OUT/"R3XC"


def choices(x):
    return torch.cat((x.point.argmax(-1,keepdim=True),x.reverse.argmax(-1),x.pen.argmax(-1)),1)


def odds(x,terms):
    p=x.point.argmax(-1)
    return (p,(x.reverse.argmax(-1)==terms.label).all(-1),
            (x.pen.argmax(-1)==terms.drawing).all(-1))


def trace(model,lesson,case,law,schedule):
    # All probes are passive. Each new message reaches the state once.
    start=Clock(law,lesson.conductance,lesson.rate,lesson.charge)
    seen=[]
    points=[]
    for v in sample(start,3,schedule):
        at=lesson._replace(charge=v.float())
        seen.append(v)
        points.append(choices(model.output(at)))
    waiting=model.observe(case.noise,at)
    cues=[case.second,case.second._replace(pixels=torch.zeros_like(case.second.pixels)),case.same]
    states=[model.observe(k,waiting) for k in cues]
    for choice in states[1:]:
        assert torch.equal(choice.conductance,states[0].conductance)
        assert torch.equal(choice.rate,states[0].rate)
    # Simultaneously measure three rival probes from the same pre-cue state.
    plain,blank,tie=states
    q=torch.stack([s.charge for s in states],2)
    end=Clock(law,plain.conductance,plain.rate,q)
    during=[]
    for pack in sample(end,8,schedule):
        a,b,c=pack.float().unbind(2)
        seen.extend(pack.unbind(2))
        after=plain._replace(charge=a)
        chosen=model.output(after)
        choice=chosen.point.argmax(-1)
        pictured=model.output(blank._replace(charge=b))
        refused=model.output(tie._replace(charge=c))
        points.extend((choices(chosen),choices(pictured),choices(refused)))
        during.append(choice)
    _,word,draw=odds(pictured,case)
    decline=refused.point.argmax(-1).eq(3)
    bits=dict(point=choice==case.point,word=word,draw=draw,decline=decline)
    have=torch.stack(during)==case.point
    order=torch.arange(1,9)[:,None]
    first=torch.where(have,order,9).min(0).values
    trajectory=torch.stack(seen)
    assert trajectory.min()>=-1.e-6 and trajectory.max()<1.0001
    drift=max((trajectory[:3].sum(-1)-lesson.charge.double().sum(-1)).abs().max().item(),
              (trajectory[3:].view(8,3,*trajectory.shape[1:]).sum(-1)-
               q.double().sum(-1).permute(2,0,1)).abs().max().item())
    assert drift<1.e-5
    return dict(charge=trajectory,point=torch.stack(points),first=first,bits=bits,drift=drift)


def binary(arr):
    return "".join(map(str,arr.int().tolist()))


def save_path(data,ref,original):
    error=(data["charge"]-ref["charge"]).abs()
    distances=.5*error.sum(-1)
    impact=(data["point"]!=ref["point"]).any(0).any(-1)
    return dict(bits={k:binary(t) for k,t in data["bits"].items()},
               changed=binary(impact),first=binary(data["first"]),maximum=error.max().item(),
               drift=data["drift"],mean_tv=distances.mean().item(),peak_tv=distances.max().item(),
               original=binary((data["point"]!=original["point"]).any(0).any(-1)),
               earlier=binary(data["first"]<original["first"]),later=binary(data["first"]>original["first"]))


@torch.inference_mode()
def run(tags):
    book=Dialogue("cpu",True,TEXT)
    worlds=[exam(book,s,4,3,True,n=N) for s in SALTS]
    for tag in tags:
        model=factory(tag,"cpu")
        record=dict(tag=tag,worlds=N,model=checksum(model.control),cases=[])
        for salt,case in zip(SALTS,worlds,strict=True):
            lesson=model.observe(case.story)
            original=None
            for law in LAWS:
                reference=None
                for name,schedule in SCHEDULE.items():
                    tr=trace(model,lesson,case,law,schedule)
                    if name=="10":
                        reference=tr
                        if original is None:
                            original=tr
                    record["cases"].append(dict(salt=salt,law=law,schedule=name,proof=case.proof,
                                               **save_path(tr,reference,original)))
            print("checked",tag,salt,flush=True)
        save(SITE/(tag+".json"),record)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--models",nargs="+",choices=TAGS)
    op=cli.parse_args()
    torch.set_num_threads(1)
    if op.check:
        selftest()
    else:
        run(op.models or TAGS)
