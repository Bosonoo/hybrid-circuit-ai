"""POSTSEAM. Branch from a restored simulated desk. Examiner interventions only.

A numerical check on where a piece was lost, not an acting policy.
No proposal from this file is delivered to a device or an application.
"""
from pathlib import Path
from time import monotonic
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagekeep_run as desk
from pagekeep_run import policy,room,w,original,r,actor
from broadsheet_run import recovered,gap,page
from incharacter_cases import short
from broadsheet_scores import words,performance


def code():
    return w.digest(Path(__file__))


def signals(net,seen):
    item=net.sensor.encode(seen)
    assert item is not None
    x=torch.from_numpy(item.contacts[None])
    age,features,_=torch.from_numpy(item.lag[None]).split((131,512,3),1)
    source=net.readout.net.hear(x)
    gate,_=net.readout.permission(features,None)
    return source,age,gate


def seek(net,prior,current,age):
    read=net.readout.net
    _,view=policy.valve.combine(prior,current,torch.zeros(1))
    return read.select(view,age).softmax(1)


def spell(net,state,evidence,g,first):
    branch=state.detected.clone()
    branch[0,0]=g
    s=state._replace(detected=branch,evidence=evidence)
    signal=net.readout
    raw=signal.currents(s.output,s.detected,s.evidence,s.onset,s.pending)[0][0]
    best=raw.masked_fill(~net.mask,-torch.inf)
    assert best[first].isfinite()and best[3].isfinite()
    gap=best[first]-torch.cat([best[:first],best[first+1:]]).max()
    seq=[]
    invalid=0
    for _ in range(192):
        next_,active,blocked,_=actor.propose(signal,s,net.mask)
        invalid+=int(blocked.item())
        chosen=int(next_.item())
        seq.append(chosen)
        if chosen==3:break
        s=actor.advance(net.clock,signal,s,next_,active)
    score=dict(out=w.stamp(seq),length=len(seq),end=int(seq[-1]==3),blocked=invalid,
          first=int(seq[0]==first),stopped=int(seq[0]==3),
          rank=int((best>best[first]).sum().item())+1,margin=float(gap),
          start_prob=float(best.softmax(0)[first]),end_prob=float(best.softmax(0)[3]))
    return seq,score


def examine(net,pair,atlas,source,config,proof,task,j,reverse):
    path=source/("case%02d"%j)
    info=w.read(path.with_suffix(".json"))
    record=info["record"]
    assert w.digest(path.with_suffix(".json"))==proof["records"][path.name]
    assert w.digest(path.with_suffix(".npz"))==info["seal"]
    assert record["identity"]==w.stamp(task)
    steps=record["through"]
    post=steps[2]
    delivered=performance(net.sensor.tokenizer,task,record,{})[2]
    truth=int(task["posts"][2][1]=="new")
    assert task["task"]=="update" and task["posts"][2][1]in ("new","tool")
    originals=(task["original"],task["changed"])
    correct=originals[truth]["tool"]
    rival=originals[1-truth]["tool"]
    ids=net.sensor.table
    gold=ids[correct]
    other=ids[rival]
    assert gold!=other
    leg=steps[1]
    past=dict(j=j,actual=truth,gold=gold,other=other,casefile=proof["records"][path.name],archive=info["seal"],
         snapshot=record["snapshot"],delivered=int(delivered["right"]and delivered["delivery"]),
         quiet_attempt=int(bool(leg["active"]or any(x!=3 for x in leg["issued"]))),
         quiet_effect=int(bool(leg["applied"]or leg["attempts"]or leg["typed"]or leg["submitted"])),
         first_write=steps[0]["write"],edit_write=steps[1]["write"],ask_write=post["write"],
         open=post["gate"],peak=post["peak"],contact=post["word"],sampled=w.stamp(post["issued"]),
         proposed=len(post["issued"]),responses=[])
    if not all(x["visible"]and x["accepted"]and x["edge"]==1 for x in steps[:3]):
        return dict(past,available=0)
    with np.load(path.with_suffix(".npz"),allow_pickle=False)as z:arr=dict(z)
    assert original.stamp(arr)==past["snapshot"]
    s,p,log=recovered(arr,atlas)
    assert log==steps[:2] and not record["held"]and s.elapsed==record["boundary"]
    s=gap(net,s,p)
    p.post(atlas,*page(atlas,config["face"],task,2))
    image=p.frame().copy()
    item=policy.receive(net,image,s.working.impression,False)
    assert item is not None and r.signal(item)==post["heard"]
    assert actor.equal(item,net.sensor.encode(task["posts"][2][0]))
    _,after,seen=policy.tick(net,image,s)
    assert actor.equal(seen,item) and r.fingerprint(after.working.speech)==post["prior"]
    initial=policy.begin(net,s.working.speech,item)
    stored=s.working.speech.detected[:,3:]
    assert desk.fitting.index(stored[0])==steps[1]["retained"]
    field=net.readout.net.initial(1)
    full=[]
    for k in (0,1):
        x,_,g=signals(net,task["posts"][k][0])
        assert steps[k]["write"]==float(g)
        field,_=policy.valve.combine(field,x,g)
        full.append(x)
        assert desk.fitting.index(field.flatten())==steps[k]["retained"]
    assert torch.equal(stored,field.flatten(1))
    question,age,g=signals(net,task["posts"][2][0])
    assert float(g)==post["write"]
    _,view=policy.valve.combine(field,question,g)
    natural=net.readout.net.select(view,age).softmax(1)
    assert torch.equal(natural,initial.evidence) and float(initial.detected[0,0])==post["gate"]
    assert float(natural.max())==post["peak"]and int(natural.argmax())==post["word"]
    bare=[signals(net,z["setup"])[0]for z in originals]
    target=torch.zeros_like(natural)
    target[0,gold]=1.
    branches={"natural":natural,"hold":seek(net,field,question,age),
             "full":seek(net,full[truth],question,age),"clean":seek(net,bare[truth],question,age),
             "wrong":seek(net,bare[1-truth],question,age),"target":target}
    first=int(net.readout.letters[gold,0])
    table={}
    # All read controls return exactly to the same unedited writer.
    marker=r.fingerprint(initial)
    order=list(branches.items())
    for source,mass in order[::-1]if reverse else order:
        for arm,level in (("normal",post["gate"]),("silent",0.),("force",1.)):
            seq,result=spell(net,initial,mass,level,first)
            text=short(words(net.sensor.tokenizer,seq))
            if source=="natural"and arm=="normal":
                old=post["issued"]
                assert seq[:len(old)]==old
                if old and old[-1]==3:assert seq==old
            assert r.fingerprint(initial)==marker
            row=dict(source=source,arm=arm,**result,word=int(mass.argmax()),top=float(mass.max()),
                     true_mass=float(mass[0,gold]),wrong_mass=float(mass[0,other]),
                     right=int(result["end"]and text==correct),mistake=int(result["end"]and text==rival))
            table[source,arm]=row
    assert len({v["out"]for (_,a),v in table.items()if a=="silent"})==1
    return dict(past,available=1,start=marker,responses=[table[k]for k in sorted(table)])


@torch.no_grad()
def run(h,i,group,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and not sys.flags.optimize and sys.flags.isolated
    assert i in (1,2,3)and group in desk.trials.SERIES and phase in ("exam","replay")
    room(h)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=monotonic()
    net,pair,config=desk.retrieve(h,i,"keep")
    atlas,pin=desk.desk.surface.atlas(h)
    subjects=desk.trials.panels(group)
    src=desk.place(h,i,"keep")/group
    old=w.read(src/"exam.json")["proof"]
    assert w.read(src/"replay.json")["proof"]==old and old["policy"]==config["policy"]
    assert old["files"]==desk.scripts() and pin==old["atlas"]and old["desk"]==w.stamp(subjects)
    checks={}
    opposite=phase=="replay"
    for j in ((7,6,5,4)if opposite else (4,5,6,7)):
        checks[str(j)]=examine(net,pair,atlas,src,config,old,subjects[j],j,opposite)
        print(i,group,phase,j,checks[str(j)]["available"],round(monotonic()-t,1),flush=True)
    out=dict(seed=i,panel=group,source=w.digest(src/"exam.json"),restored=w.digest(src/"replay.json"),
           method=code(),policy=config["policy"],arms=checks)
    dest=h/("v2postseam"+str(i))/group
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(phase+".json")
    if opposite:assert out==w.read(dest/"exam.json")["proof"]
    if file.is_file():assert w.read(file)["proof"]==out
    else:w.write(file,dict(proof=out,seconds=monotonic()-t))
    print(i,group,phase,w.stamp(out),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
