"""Does the speaker itself learn new names? Direct-text diagnostic only."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import quill_test as old
import quill_world as q
import recall_test as r
import release
import thread_memory as t
import thread_world as w
from trainer import now
from visit_full import fp
import voice_test as v


TARGET=dict(ack="expected",immediate="wanted",delayed="wanted",change="revised",corrected="donor")
KEYS=tuple(TARGET)


def identify(checkpoint):
    net,d=assembly.load(checkpoint,"cpu")
    from trail_memory import Trail,LineTrail
    kind={t.Thread:"thread",Trail:"trail",LineTrail:"trailline"}[type(net)]
    source=parent_check(checkpoint,kind+".json")
    seed=net.core.seed
    assert d["config"]["stage"]==source["stage"]=="rehearse_"+kind
    assert source["seed"]==seed and source["sampler"]==w.TRAIN
    assert source["roles"]==list(w.ROLES) and source["sites"]==t.SITES
    prior=parent_check(source["checkpoint_parent"],"dock.json")
    assert prior["seed"]==seed and prior["sha256"]==source["source"]
    lesson=v.data(ck.locate(checkpoint).parent,"practice")
    assert lesson["sha256"]==source["teacher"]
    assert lesson["practice"]==[s for _,_,names in w.practice() for s in names]
    return net,source


def exchange(state):
    """Only the new associative contacts, no other capacitors or old bank."""
    cut=t.PREVIOUS+t.EXTRA
    left,bank,opening=t.partition(state.lkey[:,:cut])
    return state._replace(lkey=torch.cat((left,bank.roll(-1,0).flatten(1),opening.flatten(1),state.lkey[:,cut:]),1))


def remembered(state):
    return t.partition(state.lkey[:,:t.PREVIOUS+t.EXTRA])[1]


def decoded(state,role):
    # Offline inspection only. No decoding is ever returned to the model.
    bank=remembered(state)[:,w.ROLES.index(role)]
    dw=release.legacy().dw
    return [dw.decode(row[row.sum(1)>.5].argmax(1).tolist()) for row in bank]


def lesson(model,names,role,form,action,notify=None):
    n=len(names)
    other=names[1:]+names[:1]
    def pair(steps):
        a,b=zip(*steps,strict=True)
        return list(a),list(b)
    statement,expected=pair(q.tell(names,role,form))
    request,wanted=pair(q.question(names,role,form))
    different,revised=pair(q.tell(other,role,form,True))
    _,donor=pair(q.question(other,role,form))
    hello,greet=r.turn(model,model.initial(n),"Hello.")
    just,ack=r.turn(model,hello,statement)
    _,immediate=r.turn(model,just,request)
    picture,draw=r.turn(model,just,r.PICTURE)
    late,cup=r.turn(model,picture,r.CUP)
    if notify is not None:
        assert role=="dog" and not form and request==[r.QUESTION]*n
        notify(late)
    _,said=r.turn(model,late,request)
    amended,changed=r.turn(model,just,different)
    scene,redraw=r.turn(model,amended,r.PICTURE)
    after,recup=r.turn(model,scene,r.CUP)
    _,corrected=r.turn(model,after,request)
    panels=[]
    for i,s in enumerate(names):
        panels.append(dict(name=s,other=other[i],role=role,form=form,length=len(s),
           expected=expected[i],wanted=wanted[i],donor=donor[i],revised=revised[i],
           hello=greet[i],ack=ack[i],immediate=immediate[i],picture=draw[i],
           cup=cup[i],delayed=said[i],change=changed[i],redraw=redraw[i],
           recup=recup[i],corrected=corrected[i]))
    if action:
        _,borrowed=r.turn(model,exchange(late),request)
        memory=[decoded(z,role) for z in (just,late,amended,after)]
        for i,row in enumerate(panels):
            row.update(exchanged=borrowed[i],stored=memory[0][i],remaining=memory[1][i],
                       updated=memory[2][i],kept=memory[3][i])
    if len(names[0])==4:
        # Same number of characters for both preview stems. No permission
        # to replace the known value in either of these histories.
        prompt,_=pair(q.tell(other,role,form))
        imagined=[("Imagine " if j%2==0 else "Suppose ")+"m"+z[1:] for j,z in enumerate(prompt)]
        simulated,comments=r.turn(model,just,imagined)
        last,replies=r.turn(model,simulated,request)
        if action:
            delta=torch.stack([(remembered(z)-remembered(just)).abs().flatten(1).amax(1)
                                 for z in (simulated,last)]).amax(0).tolist()
        for j,row in enumerate(panels):
            row.update(preview=imagined[j],reaction=comments[j],following=replies[j])
            if action:
                row.update(drift=delta[j])
    return panels


def counts(rows):
    return {k:sum(a[k]==a[goal] for a in rows) for k,goal in TARGET.items()}


def bundled():
    tests=w.spellings()
    for start in range(0,len(tests),25):
        yield "old125",start//25,"dog",0,tests[start:start+25]
    for j,(role,size,names) in enumerate(w.held()):
        yield "new",j,role,j%2,names


def collect(net,prior,source,folder):
    first=time.perf_counter()
    rows=[]
    base=[]
    for name,j,role,form,names in bundled():
        mark=(lambda s:v.bookmark(folder,net.core,source,s)) if name=="old125" and j==0 else None
        x=lesson(net.core,names,role,form,True,mark)
        y=lesson(prior.core,names,role,form,False)
        for row in x+y:
            row.update(group=name,block=j)
        ck.record(folder/f"{name}_{j:02d}.json",dict(rows=x,parent=y))
        rows.extend(x)
        base.extend(y)
        print(name,j,role,len(names[0]),list(counts(x).values()),list(counts(y).values()),
              round(time.perf_counter()-first,1),flush=True)
    assert len(rows)==len(base)==len({q["name"] for q in rows})==365
    ck.record(folder/"learned.json",dict(rows=rows,counts=counts(rows)))
    ck.record(folder/"parent.json",dict(rows=base,counts=counts(base)))
    return rows,base


def legacy(net,prior,source,folder):
    proof=v.original_test(net,folder,source)
    short=v.data(folder,"retell")["panels"]
    proof["late"]={a["part"]+"_"+a["test"]:a["exact"] for a in short
                    if a["test"] in ("late","corrected_late")}
    extra={}
    for family in ("long","transfer","five"):
        x=old.examine(net.core,family)
        y=old.examine(prior.core,family)
        ck.record(folder/(family+".json"),dict(fit=x,parent=y))
        for a,b in zip(x["rows"],y["rows"],strict=True):
            assert all(a[k]==b[k] for k in ("test","part","name","prompt","wanted"))
        loss=[a for a,b in zip(x["rows"],y["rows"],strict=True) if b["exact"] and not a["exact"]]
        extra[family]=dict(n=len(x["rows"]),lost=len(loss),
                  pictures=sum(a["test"].endswith(("drawing","describe")) for a in loss))
    return dict(**proof,extra=extra)


def verdict(rows,base,old_report):
    tests={}
    def high(v,n):
        return n>0 and 10*v>=9*n
    for size in w.LENGTHS:
        part=[z for z in rows if z["length"]==size and z["group"]=="new"]
        assert len(part)==48
        for name in ("immediate","delayed","corrected","change"):
            tests[name+str(size)]=high(counts(part)[name],48)
    study=[z for z in rows if z["group"]=="old125"]
    assert len(study)==125
    tests["three"]=high(counts(study)["delayed"],125)
    tests["corrected_three"]=high(counts(study)["corrected"],125)
    right=[z for z in rows if z["delayed"]==z["wanted"]]
    tests["swap"]=high(sum(z["exchanged"]==z["donor"] for z in right),len(right))
    tests["gain"]=2*(len(right)-counts(base)["delayed"])>=len(rows)
    tests["old"]=not (old_report["lost"] or old_report["familiar"])
    assert len(old_report["late"])==4
    tests["retell"]=all(high(x,r.N) for x in old_report["late"].values())
    tests["drawings"]=not (old_report["drawings"] or sum(m["pictures"] for m in old_report["extra"].values()))
    preview=[z for z in rows if "preview" in z]
    assert len(preview)==len({r["preview"] for r in preview})==48
    tests["hypothetical"]=all(r["drift"]==0. and r["following"]==r["wanted"] for r in preview)
    return tests


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    net,source=identify(a.checkpoint)
    first=time.perf_counter()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(checkpoint=a.checkpoint,sha256=source["sha256"],seed=source["seed"],
          device="cpu",os_input=False,updates=0,usd=0.,privileged="direct characters",held=w.TEST)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    if a.previous:
        prev=ck.private(a.previous)
        assert v.data(prev,"settings")["sha256"]==source["sha256"]
        result=v.repeat(net.core,prev,source)
        ck.record(folder/"replay.json",dict(**meta,previous=a.previous,**result,seconds=time.perf_counter()-first))
        print("replay",result,flush=True)
        assert result["passed"]
        return
    prior,_=assembly.load(source["checkpoint_parent"],"cpu")
    rows,base=collect(net,prior,source,folder)
    proof=legacy(net,prior,source,folder)
    marks=verdict(rows,base,proof)
    ck.record(folder/"score.json",dict(**meta,counts=counts(rows),parent=counts(base),old=proof,
                 tests=marks,screen=all(marks.values()),seconds=time.perf_counter()-first))
    print(counts(rows),proof,[k for k,x in marks.items() if not x],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--previous")
    run(p.parse_args())
