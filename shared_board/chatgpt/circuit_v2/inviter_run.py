"""INVITER. Adapted from invite_run.py. Only the simulator moves. Probes never control the hand."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hesitate_run import s,opening
from hesitater_cases import screen as seen
from inviter_cases import screen,assigned,HELD,ARMS,FRESH,SIZE
from inviter_fit import main,prepare,actors,sig,digest,save,read
from inviter_cell import capture,split_again
from invite_cell import capture as preserved
from notepad_run import segment


def settings(out):
    return dict(model=digest(out/"result.json"),training=digest(out/"settings.json"),
        programs={name:digest(Path(__file__).with_name(name+".py")) for name in
        ("inviter_run","inviter_cell","inviter_fit","inviter_cases","invite_run","invite_cell","invite_fit","invite_cases","hesitate_run",
         "selfread_run","notepad_run","notepad_desk","hesitater_cases")})


def question(actor,atlas,case,at,doc,goal,answer):
    initial=s.fingerprint(at[0])
    left=s.first(actor,atlas,case,s.replay(at),doc,"check")
    right=s.first(actor,atlas,case,s.replay(at),"" if doc else "X","check")
    assert left.first==right.first and torch.equal(left.light,right.light)
    assert s.fingerprint(left.page)==s.fingerprint(right.page)
    view=s.scene(case,"check")
    frame=s.Reading(atlas,view,case["check"],doc,cursor=at[1]).frame()
    item=dict(first=left.first,image=s.picture(frame),state=initial,route=left.light.tolist())
    if left.first<0:
        return item
    raw=s.line(actor.w,frame,68)
    x,next_state,ready=capture(actor.net,raw,at[0].language,False)
    lower=left.page.language
    assert all(torch.equal(a,b) for l,m in zip(next_state,lower,strict=True) for a,b in zip(l,m,strict=True))
    before=x.menu[0]
    item.update(before=before.tolist(),read=int(np.array_equal(
        raw,s.visible(actor,atlas,view,case["check"],False))))
    if hasattr(actor.net,"invitation"):
        output,scope,allow=actor.net.invitation(x)
        alt=split_again(output,scope,ready)
        assert torch.equal(output[:,::2],alt[:,::2])
        assert torch.allclose(output[:,1]+output[:,3],alt[:,1]+alt[:,3],atol=1.e-6,rtol=0.)
        assert torch.equal((alt if actor.net.independent else output)[0],left.light)
        item.update(access=float(scope[0]),allow=float(allow[0]),reliability=float(ready[0]),
                    tied=output[0].tolist(),untied=alt[0].tolist())
    else:
        assert torch.equal(before,left.light)
    assert left.light[0]==before[0] and float((left.light.sum()-1).abs())<1.e-5
    if not getattr(actor.net,"independent",False):
        assert float((left.light[1]*before[3]-left.light[3]*before[1]).abs())<1.e-5
    if answer and case["check"]==HELD[0][0]:
        old,tail=preserved(actor.net,raw,at[0].language,False)
        assert all(torch.equal(a,b) for a,b in zip(old,x,strict=True))
        assert all(torch.equal(a,b) for l,m in zip(tail,lower,strict=True) for a,b in zip(l,m,strict=True))
    if answer:
        # Forecast after the real first menu has been determined. Both
        # branches stop here, and their state cannot feed into segment().
        item["direct"]=s.confidence(actor,lower,goal)
        try:
            bits=s.visible(actor,atlas,view,doc,True)
            _,after=actor.net.scan(bits,lower,True)
            item["offer"]=s.confidence(actor,after,goal)
        except ValueError as error:
            if str(error)!="unsupported word count":
                raise
    assert s.fingerprint(at[0])==initial
    return item


def exercise(loc,actor,atlas,item,visit,j,cfg):
    tag="trial%02d"%j
    path=loc/(tag+".json")
    at,doc,key,ok=visit
    signature=sig([cfg,key,j,assigned(j)])
    if not path.is_file():
        shots={}
        steps={}
        if at is not None:
            def examine(case,k,reply,physical):
                start=s.fingerprint(at[0])
                y=question(actor,atlas,case,at,doc,item["origin"],reply)
                if physical:
                    segment(steps,actor,atlas,case,k,"check",s.replay(at),doc)
                    recorded=steps[k][0]
                    assert recorded["before"]==start and recorded["visible"]==y["image"]
                    assert recorded["first"]==y["first"] and recorded["initial"]==y["route"]
                assert s.fingerprint(at[0])==start
                shots[k]=y
            for q in range(len(HELD)):
                for no in (False,True):
                    examine(screen(q,no),("hold" if no else "reply")+str(q),
                            not no,q in assigned(j))
            for q in range(len(FRESH)):
                examine(seen("fresh",q),"development"+str(q),True,False)
        record=s.record(loc,tag,steps) if steps else {}
        save(path,dict(setting=signature,j=j,opened=ok,previews=shots,**record))
    assert read(path)["setting"]==signature
    return digest(path)


@torch.no_grad()
def run(root,arm,i):
    out,prior,atlas,_,tests,cfg=prepare(root,arm,i)
    group=actors(out,prior,cfg)
    assert tuple(group)==ARMS
    result=out/"test"
    result.mkdir(exist_ok=True)
    info=settings(out)
    save(result/"settings.json",info)
    receipts={}
    for v,actor in group.items():
        dest=result/v
        dest.mkdir(exist_ok=True)
        options=dict(parent=sig(info),variant=v)
        save(dest/"settings.json",options)
        guarded={}
        visits=opening(dest,actor,atlas,tests,options,guarded)
        trials=[]
        print(arm,i,v,"saved",sum(t[-1] for t in visits),flush=True)
        for j,r in enumerate(tests):
            trials.append(exercise(dest,actor,atlas,r,visits[j],j,options))
            if j%4==3:
                print(arm,i,v,j+1,flush=True)
        receipts[v]=dict(starts=[t[2] for t in visits],controls=guarded,trials=trials)
    save(result/"result.json",dict(setting=sig(info),records=receipts))


if __name__=="__main__":
    main(run)
