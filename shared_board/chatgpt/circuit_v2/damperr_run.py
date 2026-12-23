"""DAMPERR. A context-dependent input change and two controls, on CPU."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damper_run as d
import damperr_cell as cell
from keyway_cell import colour
from damper_run import base,room,w,freeze,STEPS,RATE,BATCH,KINDS

ARMS=("start","constant","shuffled","rim")
ROOT=Path(__file__).resolve().parent


def stamp():
    return {**d.methods(),**{k:w.digest(ROOT/(k+".py"))for k in
        ("damperr_run","damperr_cell","keyway_cell")}}


def reference(h,i):
    root=h/f"v2damper{i}"
    r=w.read(root/"replay.json")["proof"]
    assert r==w.read(root/"exam.json")["proof"]and r["files"]==d.methods()
    def result(k):
        f=root/(k+".json")
        assert w.digest(f)==r["runs"][k]
        return w.read(f)
    return r,result,w.digest(root/"replay.json")


def verify_rims(h,i,digest):
    # Rebuild the exact pixels used in d.setup. Test the idle peer as well.
    atlas,_,_,identity=base.inputs_at(h,i)
    records=[]
    quiet=[]
    readings=[]
    for r,(*_,line) in enumerate(d.world.exam()):
        task=d.screen.plan(12+r%4)
        scene=dict(task["display"][0],face=identity["face"])
        desk=d.screen.Desk(atlas,scene,task["posts"][0][0])
        prior=desk.render()
        assert colour(prior)==0
        quiet.append(freeze(torch.from_numpy(prior.copy())))
        desk.focus=True
        desk.down=True
        desk.break_in(line)
        pixels=desk.render()
        records.append(freeze(torch.from_numpy(pixels.copy())))
        readings.append(colour(pixels))
    assert len(readings)==400 and set(readings)=={1}
    assert digest==w.stamp(records)
    return dict(images=digest,quiet=w.stamp(quiet),context=w.stamp(readings),n=len(readings)),readings


def contexts(i,arm):
    actual=(torch.arange(BATCH)%2).float()[None].repeat(STEPS,1)
    if arm=="constant":actual.fill_(1.)
    elif arm=="shuffled":
        g=torch.Generator().manual_seed(994177+i)
        for j in range(STEPS):
            actual[j]=actual[j,torch.randperm(BATCH,generator=g)]
        assert actual.sum(1).eq(BATCH/2).all()
    else:assert arm in ("rim","start")
    return actual


def train(original,i,arm,rows,lesson,wait,tiny):
    net=cell.Local(original,i)
    origin=w.flat(original)
    initial=w.flat(net)
    x,y,first=d.samples(i,rows,"notice")
    z=contexts(i,arm)
    for k,digest in (("course",freeze(x)),("first",first),("labels",freeze(y))):
        assert lesson[k]==digest
    assert lesson["start"]==origin
    with torch.no_grad():
        for c in (z[0],torch.zeros_like(z[0]),torch.ones_like(z[0])):
            assert torch.equal(net(x[0],c),original(x[0]))
    history=[]
    if arm!="start":
        opt=torch.optim.Adam((p for p in net.parameters()if p.requires_grad),lr=RATE,
                             foreach=False,fused=False)
        for step,(q,t,c)in enumerate(zip(x,y,z),1):
            if step%64==0:wait()
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(net(q,c),t)
            loss.backward()
            total=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            a=float(net.inward.weight.grad.norm())
            b=float(net.outward.weight.grad.norm())
            if step==1:assert a==0 and b>0
            if step==2:assert a>0 and b>0
            assert all(p.grad is None for p in original.parameters())
            history.append([float(loss.detach()),total,a,b])
            opt.step()
            if tiny and step==3:break
        assert len(history)==(3 if tiny else STEPS)
    assert w.flat(original)==origin and bool(history)==(initial!=w.flat(net))
    info=dict(original=origin,initial=initial,trained=w.flat(net),context=freeze(z),steps=history,
              exposure=lesson["exposure"]if history else 0,inputs=lesson["course"],
              labels=lesson["labels"],order=first)
    return net.requires_grad_(False).eval(),info


def score(net,images,value):
    def call(q,serial=False):
        return net(q,torch.full((len(q),),float(value)),serial)
    return base.scores(call,images)


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)
    assert mode in ("sample","exam","replay")and sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    wait=lambda:room.wait_disk(h)
    wait()
    root=h/f"v2damperr{i}"
    reverse=mode=="replay"
    tiny=mode=="sample"
    prior,lookup,digest=reference(h,i)
    rows,tests,marks,checks=d.setup(h,i)
    assert prior["proofs"]==checks
    rim,observed=verify_rims(h,i,checks["images"])
    if mode=="exam":root.mkdir(exist_ok=True)
    proof=dict(seed=i,files=stamp(),parent=digest,rim=rim,cases=prior["cases"],
               old=cell.COUNT,extra=cell.EXTRA,rate=RATE,steps=STEPS,batch=BATCH,runs={})
    print("rims",i,mode,rim["n"],flush=True)
    elapsed={}
    for kind in reversed(KINDS)if reverse else KINDS:
        original,_=base.load(h,i,kind)
        older=lookup(kind+"_start")["held"]
        teacher=lookup(kind+"_notice")["training"]
        for arm in reversed(ARMS)if reverse else ARMS:
            wait()
            k=kind+"_"+arm
            then=monotonic()
            net,fit=train(original,i,arm,rows,teacher,wait,tiny)
            shown=score(net,tests[0][:32]if tiny else tests[0],observed[0])
            print(mode,i,k,len(fit["steps"]),shown["diff"],round(monotonic()-then,2),flush=True)
            if tiny:
                if arm=="start":assert shown["outputs"]==older["new"]["outputs"][:32]
                continue
            held=dict(new=shown)
            for name,images in zip(("old","more"),tests[1:]):
                on=score(net,images,1)
                off=score(net,images,0)
                assert off==older[name]
                held[name]=on if arm=="constant"else off
                held[name+"_active"]=on
            if arm=="start":assert all(held[n]==v for n,v in older.items())
            else:
                p=root/(k+".f32")
                if not reverse and not p.exists():assert w.dump_flat(p,net)==fit["trained"]
                assert w.digest(p)==fit["trained"]
            proof["runs"][k]=base.keep(root/(k+".json"),dict(held=held,training=fit),reverse)
            elapsed[k]=monotonic()-then
    if tiny:return
    if reverse:assert proof==w.read(root/"exam.json")["proof"]
    path=root/(mode+".json")
    if path.exists():assert proof==w.read(path)["proof"]
    else:w.write(path,dict(proof=proof,elapsed=elapsed,seconds=monotonic()-start))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
