"""Continuous replies on one pointer. Private raw actions, public aggregate receipts."""
import json
from pathlib import Path
from hashlib import sha256
import sys
import time

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas
from tableau_run import (mark,code,restore,same,capture,components,line,letters)
from tableau_world import BLANK,LIMIT,Response,stamp
from tableaur_train import verified,save
from parcel_world import optical
from nickname_world import (deck,groups,Ask,legend,truth,words,SHINE,STAGES,SPLITS,CYCLES,SEED)
from nickname_cell import Legend,shift,section


def tag(form,i,cycles):
    assert form in ("PD4","GP4") and i in (1,2,3) and cycles in CYCLES
    return form.lower()+str(i)+"r"+str(cycles)


def src():
    return {k:mark(Path(__file__).with_name(k+".py").read_bytes()) for k in
            ("nickname_cell","nickname_world","nickname_run","tableaur_cell","tableau_run",
             "tableau_cell","keywayr_cell","keyway_cell","keyway_world","parcel_route")}


def fingerprint(s):
    doc=sha256()
    for a in components(s):
        doc.update(str((a.dtype,a.shape)).encode())
        doc.update(a.tobytes())
    return doc.hexdigest()


def replaced(s,n,other):
    me=section(s.role.bank,n)
    guest=section(other.role.bank,n) if other is not None else torch.zeros_like(me)
    bank=shift(s.role.bank,n,guest-me)
    return s._replace(role=s.role._replace(bank=bank))


def projected(s,n):
    a=s.role.bank
    return shift(a,n,-section(a,n))


def see(actor,s,b,d,stage,xy):
    bar=legend(b,d,stage,xy)
    blank=np.full_like(bar,255)
    trail=[]
    events=[]
    base=projected(s,actor.n)
    old=restore(s)
    for i in range(SHINE+BLANK):
        act,t=actor.act(bar if i<SHINE else blank,s)
        if i==0:
            x,y=actor.act(bar,old)
            assert np.array_equal(act,x) and same(t,y)
        trail.append(act)
        if t.role.commits.item()!=s.role.commits.item():
            events.append(i)
        s=t
        if i==SHINE:
            frozen=s
    delta=float((base-projected(s,actor.n)).abs().max())
    a=np.stack(trail)
    result=dict(stage=stage,receipt=mark(bar.tobytes()),ticks=len(trail),still=not bool(a.any()),
                commits=events,blank=same(s,frozen),drift=delta,before=fingerprint(old),
                after=fingerprint(s),tape=mark(a.tobytes()),error=s.fault)
    return s,result,a


def ask_once(actor,bank,s,d,stage,r,xy,alternatives):
    w=Ask(bank,d,r,xy)
    goal=truth(d,stage,r)
    comparison=truth(d,"change" if stage!="change" else "sham",r)
    original=w.frame()
    read=np.array_equal(letters(line(actor.w,original,68)),optical(words(d,r)))
    checks={}
    for key,t in alternatives.items():
        proposal=actor.query(original,t)
        checks[key]=int(np.array_equal(proposal.hand.expected,code(goal)))
        checks[key+"_other"]=int(np.array_equal(proposal.hand.expected,code(comparison)))
    start=fingerprint(s)
    storage=s.role.bank.clone()
    old_link=s.role.slow.clone()
    actions=[]
    after=extra=press=0
    for tick in range(LIMIT+8):
        if (w.done and tick>=w.release+8) or (not w.done and tick>=LIMIT):
            break
        a,next_state=actor.act(w.frame(),s)
        if not tick:
            u,t=actor.act(original,restore(s))
            assert np.array_equal(u,a) and same(t,next_state)
            first=next_state.hand.expected
        s=next_state
        actions.append(a)
        if w.done:
            after+=1
            extra+=int(np.any(a))
        press+=int(not w.down and a[2]>=.65)
        w.step(a)
    assert press==w.attempts
    a=np.stack(actions)
    req=5+int(d["drop"])
    silent=torch.equal(storage,s.role.bank)
    no_error=not (s.fault or s.hand.reject or w.missed or w.down or w.pending or w.wrong_field or
                  w.double or w.early or extra or w.text!=w.send or s.hand.phase)
    clean=bool(no_error and w.done and w.submit==1 and press==req==w.applied and after==8
               and w.dropped==int(d["drop"]))
    delivered=bool(w.done and np.array_equal(first,code(w.send)))
    intended=np.array_equal(first,code(goal))
    correct=bool(w.done and w.send==goal)
    result=dict(stage=stage,role=r,index=d["asks"].index(r),read=read,clean=clean,
             correct=correct,delivered=delivered,intent=intended,other=w.send==comparison,
             passed=bool(correct and intended and read and silent and clean and delivered),
             press=press,applied=w.applied,missed=w.missed,wrong=w.wrong_field,dropped=w.dropped,
             pending=len(w.pending),held=w.down,early=w.early,overlap=w.double,submitted=w.submit,
             ticks=len(a),release=w.release,quiet=after,extras=extra,issue=s.fault or s.hand.reject,
             held_bank=silent,hidden_change=float((s.role.slow-old_link).abs().max()),
             before=start,after=fingerprint(s),frame=mark(original.tobytes()),tape=mark(a.tobytes()),
             answer=mark(code(w.send).tobytes()),expected=mark(code(goal).tobytes()),
             planned=mark(first.tobytes()),start_x=xy[0],start_y=xy[1],end_x=w.x,end_y=w.y,**checks)
    return s,(w.x,w.y),result,a


def valid(movie,cards,answers):
    return bool(movie["still"] and movie["held"] and not movie["repeated"] and not movie["fault"]
                 and all(d["commits"]==[2] and d["still"] and d["blank"] and d["drift"]<=1e-5
                         and not d["error"] for d in cards)
                 and len(answers)==15 and all(v["passed"] for v in answers))


def history(actor,bank,d):
    start=Response(bank,d,0)
    xy=(start.x,start.y)
    s,movie,_,movements=capture(actor,bank,d,"original")
    tapes={"movie":movements}
    answers=[]
    cards=[]
    states={}
    original=None
    for step in STAGES:
        if step=="first":
            initial,report,t=see(actor,s,bank,d,step,xy)
            states[step]=(initial,report,t)
        else:
            s=restore(original)
            xy=previous
        s,card,t=states[step]
        cards.append(card)
        tapes[step]=t
        for r in d["asks"]:
            control=dict(erase=replaced(s,actor.n,None))
            if step!="first":
                alternative=states["sham" if step=="change" else "change"][0]
                control["opposite"]=replaced(s,actor.n,alternative)
                control["undo"]=replaced(s,actor.n,original)
            s,xy,row,tape=ask_once(actor,bank,s,d,step,r,xy,control)
            answers.append(row)
            tapes[step+str(r)]=tape
        if step=="first":
            previous=xy
            original=restore(s)
            for k in STAGES[1:]:
                states[k]=see(actor,restore(original),bank,d,k,previous)
            assert states["change"][1]["before"]==states["sham"][1]["before"]
            assert states["change"][1]["receipt"]!=states["sham"][1]["receipt"]
    return dict(scene=stamp(d),condition=d["condition"],name=d["label"],index=d["group"],
                movie=movie,cards=cards,answers=answers,passed=valid(movie,cards,answers)),tapes


@torch.inference_mode()
def run(root,family,i,cycles):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    form=tag(family,i,cycles)
    model,fit=verified(root,family,i,"paired")
    agent=Legend(root,family,i,model,cycles)
    bank,glyphs=atlas(root)
    assert glyphs==fit["alphabet"] and fit["lens"]==agent.proof["sight"]
    settings=dict(program=src(),tag=form,origin=fit["sha256"],hand=agent.proof,
               seed=i,family=family,cycles=cycles,first=4,deck=deck(),generator=SEED,alphabet=glyphs,
               n=mark(agent.n.numpy().tobytes()),steps=LIMIT,shine=SHINE,blank=BLANK)
    folder=root/("v2nickname"+form)
    folder.mkdir(exist_ok=True)
    config=folder/"settings.json"
    if config.exists():
        assert settings==json.loads(config.read_bytes())
    else:
        save(config,settings)
    total=[]
    for d in groups():
        name=d["label"]+str(d["group"])
        result=folder/(name+".json")
        if result.exists():
            data=json.loads(result.read_bytes())
            assert data["config"]==stamp(settings) and data["scene"]==stamp(d)
            total.append(data["passed"])
            continue
        start=time.perf_counter()
        data,tapes=history(agent,bank,d)
        dest=folder/(name+".npz")
        if dest.exists():
            with np.load(dest,allow_pickle=False) as test:
                assert set(test.files)==set(tapes) and all(np.array_equal(test[k],v) for k,v in tapes.items())
        else:
            with dest.open("xb") as f:
                np.savez_compressed(f,**tapes)
        data.update(config=stamp(settings),trace=mark(dest.read_bytes()),time=time.perf_counter()-start)
        total.append(data["passed"])
        save(result,data)
        print(form,name,*(sum(r[k] for r in data["answers"]) for k in ("intent","delivered","passed")),
              data["passed"],round(data["time"],2),flush=True)
    save(folder/"end.json",dict(settings=stamp(settings),history=total))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
