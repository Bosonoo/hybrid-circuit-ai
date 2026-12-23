"""KEEPWORD. Matched practice and preservation on the same permission currents."""
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import sys,os
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keepword_cases as world
import counterphrase_run as cp
import damper_run as dm
from damper_run import base,basis,screen,receive,room,w,freeze,STEPS,BATCH,RATE,KINDS

ARMS=("plain","paired","retain","both")


def files():
    return {**dm.methods(),**cp.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))
                   for k in ("keepword_cases","keepword_run")}}


def record(p):
    proof=w.read(p/"exam.json")["proof"]
    assert w.read(p/"replay.json")["proof"]==proof
    return proof


@torch.no_grad()
def prepare(h,i):
    old=h/f"v2damper{i}"
    other=h/f"v2counterphrase{i}"
    a,b=record(old),record(other)
    assert a["seed"]==b["seed"]==i and a["files"]==dm.methods() and b["files"]==cp.files()
    data,photos,marks,checks=dm.setup(h,i)
    assert w.stamp(checks)==w.stamp(a["proofs"]),[k for k in checks if w.stamp(checks[k])!=w.stamp(a["proofs"][k])]
    assert w.digest(old/"cases.json")==a["cases"]and marks==w.read(old/"cases.json")
    assert w.stamp(marks)==checks["cases"]
    series,prior=cp.observe(h,i,a)
    assert b["deck"]==w.digest(other/"frames.json")and w.read(other/"frames.json")==prior
    assert b["input"]==freeze(series)
    assert all(z["exact"]and not z["overlap"]for z in prior)
    practice=world.revised(i)
    atlas,sensors,binary,identity=base.inputs_at(h,i)
    assert identity==checks["eye"]
    camera=base.make(h/f"v2penrest{i}",i,binary,True)
    view=SimpleNamespace(sensor=SimpleNamespace(old=sensors.old,encode=lambda x:x))
    def code(s):return [k+8 for k in sensors.tokenizer.encode(s).ids]
    words=[code(q)for q,y in practice]
    labels=torch.tensor([y for q,y in practice])
    new=[data[0],(basis.padded(words),labels)]
    seen=set(map(tuple,words))
    unique=len(seen)
    def rows(x):
        return {tuple(z for z in r if z)for r in x.tolist()}
    for x,y in data:seen.update(rows(x))
    for g in photos+[series]:assert not seen.intersection(rows(g))
    pictures=[]
    ids=[]
    for r,(lead,j,n,style,y,line) in enumerate(world.cases()):
        task=screen.plan(12+r%4)
        cfg=dict(task["display"][0],face=identity["face"])
        desk=screen.Desk(atlas,cfg,task["posts"][0][0])
        desk.focus=desk.down=True
        desk.break_in(line)
        pixels=desk.render()
        read=receive(view,pixels,camera,True)
        assert read==line
        seq=code(read)
        assert tuple(seq)not in seen
        ids.append(seq)
        pictures.append(dict(row=r,lead=lead,j=j,n=n,style=style,y=y,exact=int(read==line),
                  overlap=int(tuple(seq)in seen),input=w.stamp(seq),bag=w.stamp(sorted(seq)),
                  pieces=len(seq),image=freeze(torch.from_numpy(pixels))))
    assert len(set(map(tuple,ids)))==256
    proofs=dict(damper=w.digest(old/"replay.json"),control=w.digest(other/"replay.json"),
        prior=b["deck"],input=b["input"],legacy=checks["review"],practice=checks["course"][1]["cues"],
        revised=w.stamp(words),targets=freeze(labels),unique=unique,layout=w.stamp(pictures),fresh=w.stamp(ids))
    plans=[dm.samples(i,course,"notice")for course in (data,new)]
    assert plans[0][2]==plans[1][2]
    for x,y,_ in plans:
        assert x.shape[:2]==(512,64)
        assert (y[:,1::2].sum(1)==16).all()
    for j in range(2):
        before,after=(p[j]for p in plans)
        for oldpart,newpart in ((before[:,:32],after[:,:32]),(before[:,::2],after[:,::2])):
            if j:assert torch.equal(oldpart,newpart)
            else:
                assert torch.equal(oldpart.ne(0).sum(-1),newpart.ne(0).sum(-1))
                assert torch.equal(oldpart[oldpart.ne(0)],newpart[newpart.ne(0)])
    return a,b,plans,photos+[series,basis.padded(ids)],pictures,proofs


def fit(net,plan,old,lock,wait):
    net.requires_grad_(False).eval()
    x,y,history=plan
    start=w.flat(net)
    # The earlier half of each mini-batch is interleaved at indices 0,2,...
    first=old[0][:,::2,:]
    assert first.shape[:2]==(STEPS,BATCH//2)
    assert torch.equal(x[:,::2,:].ne(0).sum(-1),first.ne(0).sum(-1))
    assert torch.equal(x[:,::2,:].flatten()[x[:,::2,:].flatten()!=0],first.flatten()[first.flatten()!=0])
    with torch.no_grad():
        logits=torch.cat([net(v)for v in first.flatten(0,1).split(256)])
        teach=logits.softmax(-1).view(STEPS,32,3)
    net.requires_grad_(True).train()
    opt=torch.optim.Adam(net.parameters(),lr=RATE,fused=False,foreach=False)
    stats=[]
    for t,(features,gold,p)in enumerate(zip(x,y,teach),1):
        if t%64==0:wait()
        opt.zero_grad(set_to_none=True)
        raw=net(features)
        hard=F.cross_entropy(raw,gold)
        regular=F.kl_div(raw[::2].log_softmax(-1),p,reduction="batchmean")
        loss=hard+.5*regular if lock else hard
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        stats.append([float(hard.detach()),float(regular.detach()),float(norm)])
        opt.step()
    net.requires_grad_(False).eval()
    assert len(stats)==STEPS
    return dict(start=start,trained=w.flat(net),steps=stats,teacher=freeze(teach),inputs=freeze(x),
                targets=freeze(y),sample=history,pieces=int(x.ne(0).sum()),pad=x.size(-1))


def run(h,i,mode):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve() and i in (1,2,3)
    assert sys.flags.isolated and not sys.flags.optimize and mode in ("check","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=monotonic()
    wait=lambda:room.wait_disk(h)
    wait()
    p=h/f"v2keepword{i}"
    rev=mode=="replay"
    a,b,plans,photos,scenes,proofs=prepare(h,i)
    print("matched",i,mode,len(scenes),proofs["unique"],[int(x.ne(0).sum())for x,y,z in plans],
          round(monotonic()-start,2),flush=True)
    if mode=="check":return
    if not rev:p.mkdir(exist_ok=True)
    proofs["deck"]=base.keep(p/"scenes.json",scenes,rev)
    info=dict(seed=i,files=files(),sources=proofs,method=dict(steps=STEPS,batch=BATCH,rate=RATE,
        alpha=.5,temperature=1.,params=basis.COUNT,torch=str(torch.__version__)),runs={})
    elapsed={}
    operations=[(k,arm)for k in KINDS for arm in ARMS]
    for k,arm in reversed(operations)if rev else operations:
        wait()
        begin=monotonic()
        tag=k+"_"+arm
        model,original=base.load(h,i,k)
        assert original==w.read(h/f"v2penrestr{i}"/"exam.json")["proof"]["proofs"]["earlier"]
        tr=fit(model,plans[int(arm in ("paired","both"))],plans[0],arm in ("retain","both"),wait)
        with torch.no_grad():
            measured=dm.assess(model,photos[:3])
            measured["order"]=base.scores(model,photos[3])
            measured["fresh"]=base.scores(model,photos[4])
        if arm=="plain":
            previous=h/f"v2damper{i}"/(k+"_notice.json")
            assert w.digest(previous)==a["runs"][previous.stem]
            r=w.read(previous)
            assert tr["trained"]==r["training"]["trained"] and tr["inputs"]==r["training"]["course"]
            assert all(measured[u]==v for u,v in r["held"].items())
            cmp=h/f"v2counterphrase{i}"/previous.name
            assert w.digest(cmp)==b["sets"][previous.stem]
            assert max(abs(q[0]-v)for q,v in zip(measured["order"]["outputs"],w.read(cmp)["stop"],strict=True))<.00002
        file=p/(tag+".f32")
        if not rev and not file.exists():assert w.dump_flat(file,model)==tr["trained"]
        assert w.digest(file)==tr["trained"]!=tr["start"]
        info["runs"][tag]=base.keep(p/(tag+".json"),dict(training=tr,held=measured),rev)
        elapsed[tag]=monotonic()-begin
        print("checked",mode,i,tag,round(elapsed[tag],2),flush=True)
    if rev:assert w.read(p/"exam.json")["proof"]==info
    final=p/(mode+".json")
    if final.exists():assert w.read(final)["proof"]==info
    else:w.write(final,dict(proof=info,seconds=monotonic()-start,elapsed=elapsed))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
