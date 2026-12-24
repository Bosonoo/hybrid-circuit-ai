"""WORKVOICE. Replay each real opening before any role transplant.
Only examiner-side copies see alternate histories or evaluations.
"""
from pathlib import Path
from time import monotonic
import sys,os,tempfile
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shipyard_run as y
from shipyard_run import Desk,live,lab,actor,w,original,cases,page,signed
import workvoice_probe as probe
from workvoice_probe import seal,b
from broadsheet_scores import words

MODES=("off","live","first","second","sham","zero")
NAMES=("job","tool","effect")
OTHER=("rival","other","wrong")


def site(h,i):
    assert i in (1,2,3)
    return h/f"v2workvoice{i}"


def scripts():
    return {**y.scripts(),**{n:w.digest(Path(__file__).with_name(n+".py"))for n in
                  ("workvoice_run","workvoice_probe","broadsheet_scores")}}


def levels(net,result,task,turn):
    _,pulse,_,_,logits=result
    rec={}
    for j,(q,z)in enumerate(zip(NAMES,OTHER)):
        col=net.sensor.table[task["original"][q]]
        other=net.sensor.table[task["original"][z]]
        u=logits[0,j]
        rank=int((u>u[col]+1e-8).sum())+1
        win=int(rank==1 and ((u-u[col]).abs()<=1e-8).sum()==1)
        rec[q]=dict(rank=rank,top=win,correct=float(u.softmax(0)[col]),blank=float(u.softmax(0)[-1]),
                    margin=float(u[col]-u[other]))
    record=dict(post=turn,pulse=seal(pulse[:,:b.RANK]),matrix=seal(logits),read=rec,
                mass=float(pulse[0,b.RANK]),update=float(result[2][0,2]))
    return record


def build(net,pair,atlas,face,task,record,root,label,again):
    assert record["layout"]==w.stamp(task)
    t=actor.start(net,live.initial(net,pair))
    p=Desk(atlas,*page(atlas,face,task,0))
    paths=[]
    verified=[]
    contact=[]
    for j in range(min(2,len(record["visits"]))):
        if j:
            assert y.ready(t.person,p)
            t,p=lab.between(net,t,p,atlas,*page(atlas,face,task,j))
        w0,_,item,_,_=probe.see(net,t,p,atlas)
        read=probe.hear(net,w0,item)
        contact.append(levels(net,read,task,j))
        t,p,row=lab.runturn(net,t,p,atlas,reverse=again)
        assert w.stamp(row)==w.stamp(record["visits"][j]),("original prefix mismatch",j)
        assert torch.equal(t.person.core.working.speech.author[:,:b.RANK],read[1][:,:b.RANK])
        path=root/(label+"_"+str(j)+".npz")
        _,saved=y.snap(t,p,path,atlas,again)
        paths.append(path)
        verified.append(dict(actual=w.stamp(row),**saved))
    return verified,contact,paths


def restore(path,atlas):
    with np.load(path,allow_pickle=False)as fp:data=dict(fp)
    t,p=lab.recover(data,atlas)
    assert y.ready(t.person,p)
    return t,p,data


def draft(net,t,p,atlas,task,record,probes,roles,donor,again,fixture=False):
    w0,pane,item,decision,device=probe.see(net,t,p,atlas)
    example=record["visits"][2]
    assert decision.tolist()==example["decision"]and device.tolist()==example["current"]
    assert lab.r.signal(item)==example["heard"]
    assert lab.checkpoint(t,p,atlas,False)[0]==example["full"]
    hearing=probe.hear(net,w0,item)
    current=hearing[1][:,:b.RANK]
    assert lab.code(current[0].tolist())==example["pulse"]
    presets=dict(off=current,live=current,first=roles[0],second=roles[1],
                 sham=current.clone(),zero=torch.zeros_like(current))
    if donor is not None:presets["other"]=donor
    modes=("off","zero")if fixture else tuple(presets)
    out={}
    for k in reversed(modes)if again else modes:
        on=k!="off"
        start=probe.lead(net,w0,item,pane,hearing,presets[k],on)
        if k=="off":
            chk=actor.consider(net,t,w0._replace(speech=start),actor.c.centres(p.frame()))
            if int(decision.argmax())==1:assert chk.desire==example["seek"]and chk.desire<=.5
        out[k]=dict(role=seal(presets[k]),begin=seal(*start),rest=seal(start.author[:,b.RANK:]),
                    **probe.generate(net,start,on))
    ref=out["off"]
    for field in ("ids","veto","first","history"):assert ref[field]==out["zero"][field],field
    assert len({u["rest"]for u in out.values()})==1
    if not fixture:assert out["live"]==out["sham"]
    speech=int(decision.argmax())==1
    expected=example["issued"]
    if speech:
        assert expected==ref["ids"][:len(expected)],"prefix mismatch"
        if example["submitted"]:
            assert expected==ref["ids"]and expected[-1]==3
            assert words(net.sensor.tokenizer,expected)==example["sent"]
    else:assert not expected
    return dict(deliberated=int(speech),submitted=int(example["submitted"]),matched=len(expected),
                drafts=out,heard=levels(net,hearing,task,2))


def examine(net,atlas,face,task,record,prefix,partner,again,fixture=False):
    verified,contact,files=prefix
    probes=[]
    roles=[]
    for j,path in enumerate(files):
        t,p,arr=restore(path,atlas)
        assert original.stamp(arr)==verified[j]["state"]
        roles.append(t.person.core.working.speech.author[:,:b.RANK].clone())
        assert seal(roles[-1])==contact[j]["pulse"]
        cfg,_=page(atlas,face,task,j+1)
        probes.append(probe.reask(net,arr,atlas,cfg,task["original"]["ask"][1]))
    result=dict(checkpoints=verified,posts=contact,probes=probes,available=0)
    if len(record["visits"])<3:return result
    t,p,_=restore(files[1],atlas)
    t,p=lab.between(net,t,p,atlas,*page(atlas,face,task,2))
    donor=None
    if partner is not None and partner[2]:
        alt=restore(partner[2][0],atlas)[0]
        donor=alt.person.core.working.speech.author[:,:b.RANK].clone()
        assert seal(donor)==partner[1][0]["pulse"]
    result["available"]=1
    result.update(draft(net,t,p,atlas,task,record,probes,roles,donor,again,fixture))
    return result


def run(h,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and sys.flags.isolated and not sys.flags.optimize
    assert phase in ("check","exam","replay")
    again=phase=="replay"
    start=monotonic()
    p=y.site(h,i)/"pair"
    source=w.read(p/"replay.json")["proof"]
    assert source==w.read(p/"exam.json")["proof"]and source["scripts"]==y.scripts()
    assert (source["seed"],source["arm"],source["style"])==(i,"pair","off")
    net,pair,receipt=y.system.load(h,i,y.READERS["pair"])
    face=receipt["source"]["earlier"]["face"]
    atlas,stamp=y.desk.surface.atlas(h)
    assert receipt["policy"]==source["policy"]and source["atlas"]==stamp
    proof=dict(seed=i,source=w.digest(p/"replay.json"),policy=source["policy"],atlas=stamp,
               scripts=scripts(),cases={})
    root=site(h,i)
    root.mkdir(exist_ok=True)
    tasks={}
    for form in cases.PANELS:
        for j,plan in enumerate(cases.cases(form)):
            key=form+"_%02d"%j
            path=p/(key+".json")
            assert w.digest(path)==source["cases"][key]
            tasks[key]=(plan,w.read(path))
    if phase=="check":
        key="paired_00"
        with tempfile.TemporaryDirectory(dir=root)as folder:
            values=[]
            for reverse in (False,True):
                arg=build(net,pair,atlas,face,*tasks[key],Path(folder),key,reverse)
                values.append(examine(net,atlas,face,*tasks[key],arg,None,reverse,True))
            assert values[0]==values[1]and values[0]["submitted"]==1
        print("WORKVOICE prefix, restart, first-proposal, free echo and bypass verified",i,flush=True)
        return
    keys=list(tasks)
    if again:keys.reverse()
    first={}
    for k in keys:
        y.room(h)
        first[k]=build(net,pair,atlas,face,*tasks[k],root,k,again)
    print("WORKVOICE",i,phase,"verified prefixes",round(monotonic()-start,2),flush=True)
    for k in keys:
        y.room(h)
        donor=None
        if k.startswith("paired"):
            other="paired_%02d"%(int(k[-2:])^1)
            donor=first[other]
            assert tasks[k][0]["posts"][1]==tasks[other][0]["posts"][1]
            assert tasks[k][0]["original"]["job"]!=tasks[other][0]["original"]["job"]
        v=examine(net,atlas,face,*tasks[k],first[k],donor,again)
        proof["cases"][k]=signed(root,k,v,again)
        print("WORKVOICE",i,phase,k,round(monotonic()-start,1),flush=True)
    if again:assert proof==w.read(root/"exam.json")["proof"]
    out=root/(phase+".json")
    if out.exists():assert w.read(out)["proof"]==proof
    else:w.write(out,dict(proof=proof,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
