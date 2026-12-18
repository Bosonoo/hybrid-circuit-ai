"""Matched checks for supported openings, isolated writing and actual replies."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import accord as a
import checkpoint as ck
import checks
import crosstalk as cross
import defer_world as dw
import fit_defer as f
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
import six_test as six
import thread_test as tt
from trainer import now
from visit_full import fp,write,read


def letter(net,state,seq):
    return net(state.v1.new_zeros(*seq.shape,160),state,seq,torch.ones_like(seq,dtype=torch.bool))


def next_ten(net,state,seq):
    result=[]
    for step in seq.split(1,1):
        state,out,top=letter(net,state,step)
        result.append(dict(state=state,out=out,top=top,token=out.argmax(-1)))
    assert len(result)==10
    return result


def suspend(folder,net,source):
    # Eleven observed characters remain after the first of seven. Stop in
    # the middle of an actual name, then replay through the closing period.
    pack=next(z for z in cross.deck() if z["size"]==7)
    scene=q.tell(pack["values"],pack["role"],pack["form"])
    state,_=r.turn(net,net.initial(cross.N),q.PREFIX[0])
    ids=r.encode([s for s,_ in scene])
    point=ids.size(1)-11
    active,_,_=letter(net,state,ids[:,:point])
    expected=torch.tensor([release.legacy().dw.encode(s[0])[0] for s in pack["values"]])
    assert torch.equal(ids[:,point-1],expected)
    key=active.lkey[:,:a.da.BASE]
    pending,_,_,_,seen=a.da.c.extra(key)
    charge=pending.view(cross.N,a.t.ROWS,a.t.SITES,a.t.VOCAB)[:,:,0].sum((1,2))
    tail=ids[:,point:point+10].clone()
    result=next_ten(net,active,tail)
    pt=write(folder,"state",dict(before=active,x=tail,steps=result,parent=source["sha256"]))
    prepared=dict(file=pt,sha256=fp(pt),observed=seen.flatten().tolist(),charge=charge.tolist(),
                  letters=pack["values"],n=cross.N,ticks=10)
    ck.record(folder/"cut.json",prepared)
    return prepared


def restore(folder,previous,net,source):
    info=json.loads((ck.private(previous)/"cut.json").read_bytes())
    assert info["sha256"]==fp(info["file"])
    sample=read(info["file"],"cpu")
    assert sample["parent"]==source["sha256"]
    trial=next_ten(net,sample["before"],sample["x"])
    gap=ck.differences(trial,sample["steps"])
    exact=all(torch.equal(l["token"],p["token"]) for l,p in zip(trial,sample["steps"],strict=True))
    seen=all(z>.5 for z in info["observed"]) and all(z>.0 for z in info["charge"])
    res=dict(previous=previous,sha256=info["sha256"],parent=source["sha256"],max_error=gap,
             same=exact,n=info["n"],ticks=10,pending=seen,passed=exact and seen and gap==0.)
    ck.record(folder/"replay.json",res)
    assert gap==0 and exact
    return res


def fixtures(net,seed,root):
    origin=json.loads((release.HOME/"release.json").read_bytes())["fixtures"][seed-1]
    parent,_=assembly.load(root,"cpu")
    old=checks.retention(parent,seed)["answers"]
    new=checks.retention(net,seed)["answers"]
    assert len(old)==len(new)==len(origin["wanted"])==12
    return [dict(i=i,wanted=want,parent=prior,said=observed,loss=(prior==want!=observed))
            for i,(want,prior,observed) in enumerate(zip(origin["wanted"],old,new,strict=True))]


def replies(net,group):
    role=group["role"]
    lesson=q.tell(group["values"],role,group["form"])
    query=q.question(group["values"],role,1-group["form"])
    state,_=r.turn(net,net.initial(cross.N),q.PREFIX[0])
    state,ack=r.turn(net,state,[x[0] for x in lesson])
    state,_=r.turn(net,state,group["picture"])
    _,pic=r.turn(net,state,group["draw"])
    _,spoke=r.turn(net,state,[x[0] for x in query])
    return [dict(i=i,role=role,value=v,wanted=query[i][1],name=spoke[i],image=pic[i],
                 draw=group["wanted"],ack=ack[i],expected=lesson[i][1],stored=s)
            for i,(v,s) in enumerate(zip(group["values"],tt.decoded(state,role),strict=True))]


def speech(net,folder,source,seed):
    groups=list(cross.deck())
    fixture=fixtures(net,seed,source["dock"])
    ck.record(folder/"fixture.json",fixture)
    print("fixture",sum(x["loss"] for x in fixture),"lost",flush=True)
    start=time.perf_counter()
    totals=[]
    for i,group in enumerate(groups):
        batch=replies(net.core,group)
        for item in batch:
            item["block"]=i
        ck.record(folder/f"talk_{i:02d}.json",batch)
        totals.extend(batch)
        if i%4==3:
            print(i+1,sum(v["wanted"]==v["name"] for v in totals),len(totals),
                  round(time.perf_counter()-start,2),flush=True)
    return dict(n=len(totals),names=sum(v["wanted"]==v["name"] for v in totals),
        old=sum(v["said"]==v["wanted"] for v in fixture),lost=sum(v["loss"] for v in fixture),
        images=sum(v["image"]==v["draw"] for v in totals),proof=six.fingerprint(groups))


def banks(net,folder,source):
    prior=ck.locate(source["parent"]).parent
    trained=net.preference
    rule=dict(weight=trained.weight,bias=trained.bias)
    panels=[]
    for transfer in (False,True):
        tag="novel" if transfer else "direct"
        for i,scene in enumerate(dw.record(False,transfer)):
            canonical=json.loads((prior/f"{tag}_{i:02d}.json").read_bytes())
            assert dw.fingerprint(scene)==canonical["world"] and scene["rows"]==canonical["examples"]
            data=f.branch(net,scene,True,True)
            out=f.trial_rows(rule,"late",scene,data)
            # Verify the offline decision against the installed transition.
            valid=scene["valid"][:,-1]
            light=torch.nn.functional.one_hot(scene["lamp"][:,-1],a.t.VOCAB).float()
            current=net.contact(data["boundary"],light,valid)[0][:,:a.t.CONTACTS]
            expected=torch.where(torch.tensor([z["accepted"] for z in out])[:,None],data["yes"],data["no"])
            assert torch.equal(current,expected)
            ck.record(folder/f"{tag}_{i:02d}.json",dict(world=canonical["world"],rows=out,
                      examples=scene["rows"],parent=canonical["results"]["late"]))
            panels.append(dict(part=tag,index=i,role=scene["role"],size=scene["size"],n=len(out),
                exact=sum(x["exact"] for x in out),read=sum(x["read"] for x in out),
                unrelated=sum(x["other"] for x in out),
                unsafe=sum((not z["desired"]) and (y["other"] or y["change"])
                      for z,y in zip(scene["rows"],out,strict=True))))
        print(tag,sum(x["exact"] for x in panels if x["part"]==tag),flush=True)
    assert sum(x["n"] for x in panels)==4800
    return dict(panels=panels)


@torch.no_grad()
def run(opts):
    t=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    net,d=assembly.load(opts.checkpoint,"cpu")
    mode=net.method
    source=parent_check(opts.checkpoint,"accord_"+mode+".json")
    assert type(net) is a.CHOICES[mode] and source["method"]==mode
    assert d["config"]["stage"]==source["stage"]=="rehearse_accord_"+mode
    assert source["dock_sha"]==fp(source["dock"]) and source["source"]==fp(source["parent"])
    seed=net.core.seed
    assert seed==source["seed"]
    folder=ck.private(opts.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=opts.checkpoint,sha256=source["sha256"],method=mode,
              dock=source["dock_sha"],parent=source["source"],task=opts.task,
              os_input=False,device="cpu",usd=0.,updates=0,at=now())
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source()))
    if opts.task=="replay":
        assert opts.previous
        print(restore(folder,opts.previous,net.core,source),flush=True)
        return
    assert not opts.previous
    if opts.task=="speech":
        if mode=="all":
            suspend(folder,net.core,source)
        res=speech(net,folder,source,seed)
    elif opts.task=="bank":
        res=banks(net.core,folder,source)
    else:
        cases=list(six.panels(True))
        for pack in cases:
            result=six.examine(net.core,pack)
            ck.record(folder/("six_"+str(pack["block"])+".json"),result)
            print(pack["block"],pack["changed"],round(time.perf_counter()-t,2),flush=True)
        res=dict(histories=len(cases)*six.PER,proof=six.fingerprint(cases),origin=six.FRESH)
    ck.record(folder/"exam.json",dict(**meta,**res,seconds=time.perf_counter()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("speech","bank","six","replay"),required=True)
    p.add_argument("--previous")
    run(p.parse_args())
