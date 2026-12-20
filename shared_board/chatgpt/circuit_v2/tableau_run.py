"""Autonomous movie, blank, and physical response. No OS or host action."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from keyway_cell import line
from parcel_cell import State
from parcel_world import optical,TRANSFER,KEPT,answers
from tableau_cell import Slate,Observer,View,Pen,letters,tags,patches
from tableau_world import (groups,Response,cast,stamp,prompt,animation,VARIANTS,
                           OBJECTS,BLANK,LIMIT,atlas,slots)
from tableau_train import slug,arguments,sources,load_actor,save


def mark(x):
    return sha256(x).hexdigest()


def components(s):
    values=(*s.role,s.time,s.prior,s.seen,s.steady,*s.hand,s.fault)
    return tuple(x.numpy().copy() if torch.is_tensor(x) else np.asarray(x).copy() for x in values)


def same(a,b):
    return all(u.dtype==v.dtype and np.array_equal(u,v)
               for u,v in zip(components(a),components(b),strict=True))


def restore(s):
    io_bytes=io.BytesIO()
    np.savez(io_bytes,*components(s))
    io_bytes.seek(0)
    with np.load(io_bytes,allow_pickle=False) as archive:
        fields=[archive[k] if archive[k].ndim else archive[k].item() for k in archive.files]
    r=[torch.from_numpy(z) for z in fields[:4]]
    twin=View(State(*r[:3]),r[3],*fields[4:7],Pen(*fields[7:-1]),fields[-1])
    assert same(s,twin)
    return twin


def historical(driver,form,seed,root):
    ref=Slate(root,form,seed,False).core.eval()
    scenes=[]
    target=[]
    for d in groups():
        u=[cast(d,"original",k) for k in range(5)]
        a,b,c=[OBJECTS[j] for j in d["shapes"]]
        prefix=[TRANSFER[0].format(a=u[0],b=u[1],o=a),TRANSFER[0].format(a=u[2],b=u[3],o=b),
                KEPT[0].format(c=u[4],p=c)]
        for z in range(5):
            scenes.append(np.stack([optical(v) for v in prefix+[prompt(d,z)]]))
        target.extend(u)
    x=torch.from_numpy(np.stack(scenes))
    y=torch.from_numpy(answers(target))
    s,a=ref.advance(x,ref.start(len(y)))
    u,b=driver.core.core.advance(x,driver.core.core.start(len(y)))
    assert all(torch.equal(v,w) for v,w in zip((*s,a),(*u,b),strict=True))
    good=(a.argmax(-1)==y).all(1)
    return dict(n=len(y),correct=int(good.sum()),identical=True,
                exact_groups=int(good.reshape(-1,5).all(1).sum()),
                proposals=mark(a.numpy().tobytes()))


def capture(actor,bank,d,v):
    ref=Response(bank,d,0)
    s=actor.birth()
    trace=sha256()
    trail=[]
    writes=[]
    first=None
    photos=[]
    for i,x in enumerate(animation(bank,d,v,(ref.x,ref.y))):
        if i==0:
            first=x
        action,future=actor.act(x,s)
        trail.append(action)
        if future.role.commits.item()!=s.role.commits.item():
            writes.append(i)
        trace.update(x.tobytes())
        s=future
    photos.extend((first,x))
    spent=len(trail)
    expected=[2,spent-d["last"]+2]
    before=s
    blank=np.full_like(x,255)
    for i in range(BLANK):
        act,s=actor.act(blank,s)
        trail.append(act)
        if not i:
            quiet=s
    through=same(s,quiet) and torch.equal(before.role.bank,s.role.bank)
    twin=restore(s)
    t=np.stack(trail)
    out=dict(variant=v,condition=d["condition"],group=d["group"],commits=writes,
             expected=expected,ticks=spent,blank=BLANK,fault=s.fault,still=not bool(t.any()),
             held=through,repeated=writes!=expected,record=trace.hexdigest(),
             bank=mark(s.role.bank.numpy().tobytes()),fee=float(torch.linalg.vector_norm(s.role.bank)),
             start=mark(first.tobytes()),end=mark(x.tobytes()),action=mark(t.tobytes()))
    return twin,out,photos,t


def contacts(actor,world,s):
    pixels=world.frame()
    u=actor.query(pixels,s)
    return u.hand.expected


def code(answer):
    return np.array([ord(z)-32 for z in answer],np.int16)


def replay_views(actor,photos,how):
    s=actor.birth()
    state,time=s.role,s.time
    keys=[]
    for m in range(2):
        x=photos[0 if how=="first" else 1 if how=="last" else m]
        image=torch.from_numpy(patches(x)[None])
        values=torch.from_numpy(tags(actor.w,x)[None])
        if how=="fixed":
            time=torch.zeros_like(time)
        state,time,term,_=actor.core.exposure(image,values,state,time)
        keys.append(term)
    return s._replace(role=state,time=time),torch.cat(keys,1)


def controls(actor,saved,bank,d,v):
    s,_,photos,_=saved[v]
    plans={k:replay_views(actor,photos,k) for k in ("normal","first","last","fixed")}
    clean,term=plans["normal"]
    donor="source" if v=="original" else "original"
    swapped=s._replace(role=s.role._replace(bank=saved[donor][0].role.bank))
    none=s._replace(role=s.role._replace(bank=torch.zeros_like(s.role.bank)))
    copies=dict(erase=none,exchange=swapped,**{k:z[0] for k,z in plans.items()})
    totals=[]
    live=term[0][term[0].norm(dim=1)>.5]
    off=live@live.T
    if len(live)>1:
        mask=~torch.eye(len(live),dtype=torch.bool)
        cosine=float(off[mask].mean())
    else:
        cosine=0.
    for k,t in copies.items():
        correct=other=flips=specific=same_item=actual=matched=0
        for role in range(5):
            scene=Response(bank,d,role)
            a=contacts(actor,scene,t)
            factual=code(cast(d,v,role))
            counter=code(cast(d,donor,role))
            same_item+=int(np.array_equal(factual,counter))
            correct+=int(np.array_equal(a,factual))
            other+=int(np.array_equal(a,counter))
            flips+=int(not np.array_equal(a,factual) and np.array_equal(a,counter))
            if not np.array_equal(factual,counter):
                specific+=1
                actual+=int(np.array_equal(a,factual))
            matched+=int(np.array_equal(a,contacts(actor,scene,s)))
        totals.append(dict(variant=v,condition=d["condition"],group=d["group"],
                           check=k,n=5,right=correct,donor=other,changed=flips,
                           targets=specific,actual=actual,untouched=same_item,
                           matches=matched,similarity=cosine,normal_bank=torch.equal(
                               clean.role.bank,s.role.bank)))
    return totals


def answer(actor,bank,d,v,role,s):
    world=Response(bank,d,role)
    goal=cast(d,v,role)
    opening=world.frame()
    q=letters(line(actor.w,opening,68))
    heard=np.array_equal(q,optical(world.question))
    track=[]
    proposal=post=poststep=rejected=0
    forecast=None
    for k in range(LIMIT+8):
        if world.done and k>=world.release+8:
            break
        if not world.done and k>=LIMIT:
            break
        action,after=actor.act(world.frame(),s)
        if not k:
            duplicate,tmp=actor.act(opening,restore(s))
            assert np.array_equal(duplicate,action) and same(after,tmp)
            forecast=after.hand.expected
            gap=float((after.role.bank-s.role.bank).abs().max())
        if world.done:
            post+=int(np.any(action))
            poststep+=1
        else:
            rejected=max(rejected,after.hand.reject)
        proposal+=int(not world.down and action[2]>=.65)
        track.append(action)
        world.step(action)
        s=after
    assert proposal==world.attempts
    intended=code(goal)
    typed=code(world.send)
    delivered=bool(world.done and np.array_equal(typed,forecast))
    right=bool(world.done and world.send==goal)
    good=bool(np.array_equal(forecast,intended))
    needed=5+int(d["drop"])
    bad=(post or world.down or world.missed or world.wrong_field or world.pending or
         world.early or world.double or world.text!=world.send or proposal>needed)
    clean=bool(not bad and world.done and poststep==8 and world.dropped==int(d["drop"])
               and world.applied==proposal==needed and world.submit==1)
    observed=np.stack(track)
    issue=("reading" if not heard else "role" if not good else
           "deadline" if not world.done else "transfer" if not delivered else
           "release" if not clean else "ok")
    result=dict(variant=v,condition=d["condition"],group=d["group"],role=role,
                guessed=good,read=heard,delivered=delivered,right=right,
                clean=clean,passed=bool(heard and good and delivered and right and clean),
                issue=issue,done=world.done,greedy=len(forecast),submit=world.submit,
                face=d["face"],delay=d["delay"],drop=d["drop"],ticks=world.time,
                accepted=world.release or 0,proposed=proposal,applied=world.applied,
                dropped=world.dropped,missed=world.missed,wrong=world.wrong_field,
                pending=len(world.pending),early=world.early,after=poststep,
                post=post,held=world.down,overlap=world.double,refused=rejected,
                fault=s.fault,retries=s.hand.retries,change_on_query=gap,
                input=mark(opening.tobytes()),out=mark(typed.tobytes()),
                predicted=mark(forecast.tobytes()),expected=mark(intended.tobytes()),
                trace=mark(observed.tobytes()))
    return result,observed


def outcome(takes,physical):
    quiet=all(p["still"] and p["held"] and not p["repeated"] and not p["fault"] for p in takes)
    okay=all(r["passed"] for r in physical)
    return quiet and okay


@torch.inference_mode()
def run(root,form,seed,clock):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model,fit=load_actor(root,form,seed,clock)
    actor=Observer(root,form,seed,clock,model)
    bank,sh=atlas(root)
    assert sh==fit["alphabet"] and actor.proof["sight"]==fit["lens"]
    tag=slug(form,clock,seed)
    folder=root/("v2tableau"+tag)
    historic=historical(actor,form,seed,root)
    first=time.monotonic()
    summary=[]
    for d in groups():
        vname=d["condition"]+str(d["group"])
        receipt=folder/(vname+".json")
        if receipt.exists():
            record=json.loads(receipt.read_bytes())
            assert record["fit"]==fit["sha256"] and stamp(d)==record["scene"]
            summary.append(record["passed"])
            continue
        saved={v:capture(actor,bank,d,v) for v in VARIANTS}
        takes=[s[1] for s in saved.values()]
        assert takes[0]["end"]==takes[1]["end"] and takes[0]["start"]==takes[2]["start"]
        assert takes[0]["start"]!=takes[1]["start"] and takes[0]["end"]!=takes[2]["end"]
        tests=[]
        phys=[]
        traces={}
        for v,(s,_,_,actions) in saved.items():
            tests+=controls(actor,saved,bank,d,v)
            traces[v]=actions
            for q in range(5):
                result,tape=answer(actor,bank,d,v,q,s)
                traces[v+str(q)]=tape
                phys.append(result)
        assert all(len({a["input"] for a in phys if a["role"]==q})==1 for q in range(5))
        output=folder/(vname+".npz")
        if not output.exists():
            with output.open("xb") as f:
                np.savez_compressed(f,**traces)
        else:
            with np.load(output,allow_pickle=False) as check:
                assert set(check.files)==set(traces)
                assert all(np.array_equal(check[k],a) for k,a in traces.items())
        ok=outcome(takes,phys)
        summary.append(ok)
        doc=dict(fit=fit["sha256"],arm=tag,scene=stamp(d),takes=takes,tests=tests,
                 trials=phys,passed=ok,trace=mark(output.read_bytes()),
                 duration=time.monotonic()-first,program=mark(Path(__file__).read_bytes()))
        save(receipt,doc)
        print(tag,vname,sum(i["guessed"] for i in phys),sum(i["delivered"] for i in phys),
              sum(i["passed"] for i in phys),ok,round(doc["duration"],2),flush=True)
    save(folder/"scores.json",dict(arm=tag,weights=fit["sha256"],earlier=historic,
         hand=actor.proof,program=mark(Path(__file__).read_bytes()),answers=summary,
         groups=stamp(list(groups()))))


if __name__=="__main__":
    run(*arguments())
