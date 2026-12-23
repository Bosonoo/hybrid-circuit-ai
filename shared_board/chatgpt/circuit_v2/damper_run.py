"""DAMPER. Fit or replay the ordinary deciding currents on interruption practice.

No proposal or score from a live device. The rendered motor context is
supplied by the examiner. Only the calibrated strip enters the decision.
"""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import os
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damper_cases as world
import broadsheet_world as screen
from broadsheet_cell import receive
from penrest_run import basis,room,freeze,w
import penrest_run as base
import penrestr_run as extra

KINDS=("rc","bag","gru")
ARMS=("start","drill","notice")
STEPS=512
RATE=.0015
BATCH=64


def methods():
    files=extra.fkeys()
    for k in ("damper_run","damper_cases","broadsheet_world","broadsheet_cell","unpress_world"):
        files[k]=w.digest(Path(__file__).resolve().parent/(k+".py"))
    return files


def check(h,i):
    p=h/f"v2penrestr{i}"
    r=w.read(p/"exam.json")["proof"]
    assert r==w.read(p/"replay.json")["proof"]
    assert r["seed"]==i and r["files"]==extra.fkeys()
    assert r["cases"]==w.digest(p/"cases.json")
    return p,r,w.read(p/"cases.json")


def setup(h,i):
    p,ref,docs=check(h,i)
    atlas,sensors,binary,identity=base.inputs_at(h,i)
    assert identity==ref["proofs"]["original"]["eye"]
    pair=base.make(h/f"v2penrest{i}",i,binary,True)
    def encode(q):return [k+8 for k in sensors.tokenizer.encode(q).ids]
    earlier,between=base.cases.review(i)
    messages=[q for *_,q,y in earlier+between]+[q for *_,q in extra.challenge.extra()]
    past=[encode(q)for q in messages]
    assert len(past)==len(docs)==6768
    for x,r in zip(past,docs):
        assert all(r[k]==v for k,v in base.cues(x).items())
    # Original optics and held-key strip, including the original tokenisation.
    policy=SimpleNamespace(sensor=SimpleNamespace(old=sensors.old,encode=lambda x:x))
    new=[]
    slips=[]
    images=[]
    for r,(group,j,n,y,line) in enumerate(world.exam()):
        task=screen.plan(12+r%4)
        scene=dict(task["display"][0],face=identity["face"])
        canvas=screen.Desk(atlas,scene,task["posts"][0][0])
        # Construct a held-key scene. No claims about reaching the key.
        canvas.focus=True
        canvas.down=True
        canvas.break_in(line)
        rgb=canvas.render()
        got=receive(policy,rgb,pair,True)
        code=encode(got)
        assert got==line and code==encode(line)
        new.append(code)
        images.append(freeze(torch.from_numpy(rgb.copy())))
        slips.append(dict(group=group,j=j,n=n,y=y,**base.cues(code)))
    assert len(new)==len({tuple(z)for z in new})==400
    reserved={tuple(seq)for seq in new+past}
    course=base.cases.practice(i)
    turns=world.practice(i)
    batches=[]
    actual=[]
    for deck in (course,turns):
        row=[encode(q)for q,y in deck]
        assert not reserved.intersection(map(tuple,row))
        batches.append((basis.padded(row),torch.tensor([y for q,y in deck])))
        actual.append(dict(cues=w.stamp(row),unique=len(set(map(tuple,row))),
                           deck=w.stamp(deck),labels=freeze(batches[-1][1])))
    assert len(course)==3168 and len(turns)==512*32
    assert freeze(batches[0][0])==ref["proofs"]["original"]["inputs"]
    assert actual[0]["labels"]==ref["proofs"]["original"]["targets"]
    checks=dict(eye=identity,earlier=ref["cases"],review=w.digest(p/"replay.json"),
        images=w.stamp(images),old=w.stamp(past),new=w.stamp(new),course=actual,
        cases=w.stamp(slips),glyphs=sum(len(q)for *_,q in world.exam()))
    return batches,[basis.padded(g)for g in (new,past[:2880],past[2880:])],slips,checks


def samples(i,batches,arm):
    (x,y),(u,v)=batches
    if arm=="drill":
        u,v=x,y
    assert arm in ("notice","drill")
    order=torch.randint(len(x),(STEPS,BATCH),generator=torch.Generator().manual_seed(673291+i))
    length=max(x.size(1),u.size(1))
    def pad(t):return torch.nn.functional.pad(t,(0,length-t.size(1)))
    index=order[:,BATCH//2:].flatten()if arm=="drill"else torch.arange(len(v))
    first=order[:,:BATCH//2].flatten()
    mixed=torch.stack((pad(x[first]),pad(u[index])),1).reshape(STEPS,BATCH,length)
    gold=torch.stack((y[first],v[index]),1).reshape(STEPS,BATCH)
    assert mixed.shape[:2]==gold.shape==(STEPS,BATCH)
    return mixed,gold,freeze(first)


def adapt(net,i,arm,data,wait,tiny=False):
    before=w.flat(net)
    if arm=="start":
        return net,dict(start=before,trained=before,steps=[],exposure=0)
    x,y,first=samples(i,data,arm)
    net.requires_grad_(True).train()
    opt=torch.optim.Adam(net.parameters(),lr=RATE,fused=False,foreach=False)
    history=[]
    for step,(q,z)in enumerate(zip(x,y),1):
        if step%64==0:wait()
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(net(q),z)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        history.append([float(loss.detach()),float(g)])
        opt.step()
        if tiny and step==3:break
    assert len(history)==(3 if tiny else STEPS)
    result=net.requires_grad_(False).eval()
    return result,dict(start=before,trained=w.flat(net),steps=history,exposure=int(x.ne(0).sum()),
                       first=first,course=freeze(x),labels=freeze(y))


def assess(net,images):
    results=[base.scores(net,x)for x in images]
    return dict(new=results[0],old=results[1],more=results[2])


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("sample","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    wait=lambda:room.wait_disk(h)
    wait()
    path=h/f"v2damper{i}"
    reverse=mode=="replay"
    data,images,marks,checks=setup(h,i)
    info=dict(seed=i,files=methods(),proofs=checks,method=dict(params=basis.COUNT,framework=str(torch.__version__),
              steps=STEPS,rate=RATE,batch=BATCH),runs={})
    additional,report,_=check(h,i)
    if mode=="exam":path.mkdir(exist_ok=True)
    if mode!="sample":info["cases"]=base.keep(path/"cases.json",marks,reverse)
    elapsed={}
    print("ready",i,mode,checks["glyphs"],len(marks),round(monotonic()-start,2),flush=True)
    for kind in reversed(KINDS)if reverse else KINDS:
        for arm in reversed(ARMS)if reverse else ARMS:
            wait()
            t=monotonic()
            label=kind+"_"+arm
            model,digest=base.load(h,i,kind)
            assert digest==report["proofs"]["earlier"]
            net,proof=adapt(model,i,arm,data,wait,mode=="sample")
            if mode=="sample":
                scores=base.scores(net,images[0][:64])
                print("sample",label,len(proof["steps"]),scores["logits"],scores["diff"])
                continue
            measured=assess(net,images)
            if arm=="start":
                earlier=h/f"v2penrest{i}"/(kind+".json")
                broad=additional/(kind+".json")
                assert w.digest(broad)==report["runs"][kind]
                assert w.read(earlier)["held"]==measured["old"]
                assert w.read(broad)["control"]==measured["more"]
            else:
                file=path/(label+".f32")
                if not reverse and not file.exists():assert w.dump_flat(file,net)==proof["trained"]
                assert w.digest(file)==proof["trained"]!=proof["start"]
            record=dict(training=proof,held=measured)
            info["runs"][label]=base.keep(path/(label+".json"),record,reverse)
            elapsed[label]=monotonic()-t
            print("fit",i,mode,label,len(proof["steps"]),round(elapsed[label],2),flush=True)
    if mode=="sample":return
    if reverse:assert w.read(path/"exam.json")["proof"]==info
    target=path/(mode+".json")
    if target.exists():assert w.read(target)["proof"]==info
    else:w.write(target,dict(proof=info,seconds=monotonic()-start,elapsed=elapsed))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
