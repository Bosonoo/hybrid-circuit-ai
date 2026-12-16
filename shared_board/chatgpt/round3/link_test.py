"""R3LINK. Full, crossed and erased trials and untouched conversation controls."""
import argparse
import json
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_runtime import Board,weights,hand_view,identities,Player
from link_state import IMAGES,FOCUS
from link_cases import World,TURN,SALTS,PANELS,PAIRS
from link_lesson import OUT,CODE,STEPS,SIZE,BATCH,signature,course
from spelling_test import verify,save,retained,OTHER_SEEDS,CODE as SPEECH,proof
from topic_session import converse
from ink_radial import CODE as HAND


def read(folder,name):
    return json.loads((folder/name).read_text(encoding="utf8"))


def check_fit(seed,code=CODE,updates=STEPS,lesson=course):
    verify(seed)
    pairs={}
    for f in "CG":
        tag=f+str(seed)
        q=read(OUT/code,tag+"_fit.json")
        assert q["steps"]==updates==sum(v["updates"] for v in q["curve"])
        assert q["tag"]==tag and q["seed"]==seed and q["batch"]==BATCH and q["records"]==SIZE
        assert q["initial"]!=q["final"] and q["streams"]==signature(lesson(seed))
        assert q["projection_difference"]<.001
        pairs[tag]=q
    a,b=pairs.values()
    for k in ("streams","practice","draw","batch","width","records"):
        assert a[k]==b[k]
    assert abs(a["parameters"]/b["parameters"]-1)<.01
    return pairs


def check_parts(ident,fit):
    tag=fit["tag"]
    speaker=read(OUT/SPEECH,tag+"_fit.json")
    motor=read(OUT/HAND,tag[0]+"PE"+tag[-1]+"_fit.json")
    assert ident==dict(ear=speaker["prior"],selector=speaker["router"],
                       spelling=speaker["final"],cross=fit["final"],hand=motor["model"])


def line(b,world,t):
    reply,limit,heard,slot,receipt=b.show(world.messages(t),world.scene(t,b.dev))
    mode,choice,peak,write,activated,tape,start=receipt
    # The public examiner records only synthetic messages and action
    # readouts. No private state or weight images go to the record.
    film=["".join(map(str,a)) for a in tape.tolist()]
    return dict(turn=t,utterance=reply,limit=limit,stimulus=heard,slot=slot.tolist(),
                event=mode.tolist(),selected=choice.tolist(),peak=peak.tolist(),
                write=write.tolist(),go=activated.tolist(),film=film,
                cursor=start.tolist(),end=hand_view(b.state).xy.tolist())


def checkpoint(b):
    return tuple(x.clone() for x in b.state)


def resume(b,snapshot):
    for x,v in zip(b.state,snapshot,strict=True):
        x.copy_(v)


def paired(b,world):
    b.begin(world.cursor)
    records=[]
    for t in range(len(TURN)):
        if t==2:
            first=checkpoint(b)
        if t==3:
            second=checkpoint(b)
        records.append(line(b,world,t))
    # Only the image components of the stored associations are
    # exchanged. The word, state of focus and physical arm stay local.
    resume(b,first)
    ink=b.state[IMAGES]
    ink.copy_(ink.roll(PAIRS,0))
    assert all(torch.equal(x,v) for i,(x,v) in enumerate(zip(b.state,first,strict=True)) if i!=IMAGES)
    different=(ink!=first[IMAGES]).flatten(1).any(-1).sum().item()
    altered=[line(b,world,t) for t in (2,3)]
    resume(b,second)
    b.state[13].zero_()
    assert all(torch.equal(x,v) for i,(x,v) in enumerate(zip(b.state,second,strict=True)) if i!=13)
    blank=line(b,world,3)
    return dict(proof=world.proof,main=records,exchanged=altered,erased=blank,different=different)


def ordinary(b,group,boundary):
    # Use the original asynchronous schedule and collect the count of
    # motor initiations outside the circuit. No control flag enters it.
    original=b.model.listen
    launches=[]
    def audit(state,idx,raw):
        heard,code,signals=b.model.observe(state,idx,raw)
        launches.extend(signals[4].tolist())
        return heard,code
    b.model.listen=audit
    try:
        result,_=converse(b.stream,group,boundaries=[6] if boundary else [],details=True)
    finally:
        b.model.listen=original
    assert len(launches)==sum(map(len,group))
    return dict(proof=proof(group),issued=sum(launches),total=len(launches),data=result)


@torch.inference_mode()
def run(seed,dev,build=Board,groups=PANELS,salts=SALTS,world=World,code=CODE,
        updates=STEPS,training=course):
    fits=check_fit(seed,code,updates,training)
    base=weights(seed)
    tests=retained(OTHER_SEEDS)
    exam={f"{s}_{p}":world(s,p) for s in salts for p in groups}
    for f in "CG":
        tag=f+str(seed)
        m=build(tag,PAIRS*2,dev,base)
        ident=identities(m.model)
        check_parts(ident,fits[tag])
        file=OUT/code/(tag+"_test.json")
        d=dict(tag=tag,identity=ident,size=m.size//m.batch,trials={},controls={})
        if file.is_file():
            d=read(file.parent,file.name)
            assert tag==d["tag"] and ident==d["identity"] and d["size"]==m.size//m.batch
        for name,w in exam.items():
            if name in d["trials"]:
                assert w.proof==d["trials"][name]["proof"]
                continue
            d["trials"][name]=paired(m,w)
            save(file,d)
            print(tag,name,flush=True)
        for name,lines in tests.items():
            if name in d["controls"]:
                assert proof(lines)==d["controls"][name]["proof"]
                continue
            d["controls"][name]=ordinary(m,lines,name=="two")
            save(file,d)
            print(tag,name,flush=True)
        del m


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--seeds",type=int,nargs="+",required=True)
    args.add_argument("--device",default="cuda")
    a=args.parse_args()
    torch.set_num_threads(1)
    for s in a.seeds:
        run(s,a.device)
