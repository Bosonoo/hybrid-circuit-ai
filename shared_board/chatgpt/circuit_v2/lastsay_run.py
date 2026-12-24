"""LASTSAY. Held-out rendered notices. No acts or external data."""
from pathlib import Path
from time import monotonic
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from types import SimpleNamespace
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastsay_cell as c
import lastsay_cases as cases
import keepword_run as earlier
from keepword_run import base,basis,screen,w,freeze,dm,STEPS,BATCH,RATE,room,receive


def files():
    return {**earlier.files(),**{k:w.digest(Path(__file__).with_name(k+".py"))for k in
           ("keybrake_cases","lampdesk_cases","lastsay_run","lastsay_cell","lastsay_cases")}}


def site(h,i):
    return h/f"v2lastsay{i}"


def prepare(h,i):
    arc=h/f"v2keepword{i}"
    prior=earlier.record(arc)
    assert prior["seed"]==i and prior["files"]==earlier.files()
    assert w.digest(arc/"rc_paired.json")==prior["runs"]["rc_paired"]
    weights=w.read(arc/"rc_paired.json")["training"]["trained"]
    atlas,sensors,binary,identity=base.inputs_at(h,i)
    pair=base.make(h/f"v2penrest{i}",i,binary,True)
    task=screen.plan(12)
    cfg=dict(task["display"][0],face=identity["face"])
    observer=SimpleNamespace(sensor=SimpleNamespace(old=sensors.old,encode=lambda x:x))
    course=base.cases.practice(i)
    updates=cases.prior.revised(i)
    material=course+updates
    lex=c.vocab(material)
    assert len(course)==3168 and len(updates)==32*512
    training={s for s,y in material}
    terms={tuple(c.terms(s))for s in training}
    rows=[]
    tests=[]
    for block,category,k,m,y,line in cases.tests():
        canvas=screen.Desk(atlas,cfg,task["posts"][0][0])
        canvas.focus=canvas.down=True
        canvas.break_in(line)
        rgb=canvas.render()
        observed=receive(observer,rgb,pair,True)
        assert observed==line
        if block=="new":assert tuple(c.terms(line))not in terms
        rows.append(dict(block=block,kind=category,k=k,m=m,label=y,held=1,seen=int(line in training),
            normal=int(tuple(c.terms(line))in terms),image=freeze(torch.from_numpy(rgb)),line=w.stamp(line)))
        tests.append(observed)
    direct,opposites=base.cases.review(i)
    for j,v in enumerate(direct+opposites):
        line,y=v[-2:]
        assert line not in training
        rows.append(dict(block="ordinary",kind="old"if j<864 else"reword",k=j,m=0,label=y,held=0,
                 seen=0,normal=int(tuple(c.terms(line))in terms),image="",line=w.stamp(line)))
        tests.append(line)
    assert len(tests)==len(rows)==3740
    assert set(lex)=={x for s in training for x in c.terms(s)}
    details=dict(seed=i,source=w.digest(arc/"replay.json"),earlier=prior["runs"]["rc_paired"],parent=weights,
        inputs=identity,tests=w.stamp(rows),lex=w.stamp(lex),words=len(lex),exposure=w.stamp(material),
        original=w.stamp(course),paired=w.stamp(updates),unique=len(training),steps=STEPS,batch=BATCH,
        count=basis.COUNT,rate=RATE,methods=files())
    return (course,updates),lex,sensors.tokenizer,rows,tests,details


def encode(read,practice,held,i):
    source=[]
    for batch in practice:
        codes=[read.code(x)for x,y in batch]
        source.append((basis.padded(codes),torch.tensor([y for _,y in batch])))
    x,y,q=dm.samples(i,source,"notice")
    ids=[read.code(v)for v in held]
    assert all(s for s in ids)
    active=set(x[x.ne(0)].flatten().tolist())
    count=len(active)
    meta=dict(inputs=freeze(x),truth=freeze(y),shuffle=q,steps=int(x.ne(0).sum()),active=count,
         effective=basis.COUNT-(4096-count)*32,heard=w.stamp(ids))
    panel=[]
    for seq in ids:
        panel.append(dict(ident=w.stamp(seq),bag=w.stamp(sorted(seq)),n=len(seq),
                          oov=sum(1 for t in seq if t not in active)))
    return x,y,basis.padded(ids),meta,panel


def fit(net,x,y,h):
    opt=torch.optim.Adam(net.parameters(),lr=RATE,foreach=False,fused=False)
    track=[]
    for t,(a,b)in enumerate(zip(x,y,strict=True)):
        if t%64==0:room.wait_disk(h)
        opt.zero_grad(set_to_none=True)
        logits=net(a)
        loss=F.cross_entropy(logits,b)
        loss.backward()
        total=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(loss)
        opt.step()
        track.append([float(loss.detach()),float(total.detach()),int((logits.argmax(1)==b).sum())])
    assert len(track)==512
    return track


def run(h,i,phase):
    assert not sys.flags.optimize and sys.flags.isolated and i in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert phase in ("check","exam","replay")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    begin=monotonic()
    room.wait_disk(h)
    practice,lex,tok,rows,held,details=prepare(h,i)
    rev=phase=="replay"
    p=site(h,i)
    if phase!="check":p.mkdir(exist_ok=True)
    refs={}
    inputs={}
    times={}
    for arm in reversed(c.ALL)if rev else c.ALL:
        start=monotonic()
        reader=c.Contacts(arm,lex,tok)
        x,y,exam,meta,panel=encode(reader,practice,held,i)
        inputs[arm]=meta
        net=c.make(i,arm)
        assert sum(t.numel()for t in net.parameters())==basis.COUNT
        if arm=="paired":
            source=h/f"v2keepword{i}"/"rc_paired.f32"
            w.load_flat(source,net,basis.COUNT,details["parent"])
        original=w.flat(net)
        if phase=="check":
            tape=exam[::93].clone()
            a=net(tape,True)
            b=net(tape)
            assert torch.isfinite(a).all()and torch.allclose(a,b,atol=1e-5,rtol=1e-5)
            print(i,arm,meta["active"],meta["steps"],flush=True)
            continue
        trace=fit(net,x,y,h)if arm!="paired"else []
        net.requires_grad_(False).eval()
        end=w.flat(net)
        assert (end==original)==(arm=="paired")
        if arm!="paired":
            file=p/(arm+".f32")
            if not rev and not file.exists():assert w.dump_flat(file,net)==end
            assert w.digest(file)==end
        scores=base.scores(net,exam)
        assert scores["diff"]==0
        evidence=dict(active=meta,live=original,trained=end,trace=trace,test=scores,tokens=panel)
        refs[arm]=base.keep(p/(arm+".json"),evidence,rev)
        times[arm]=monotonic()-start
        print("LASTSAY",phase,i,arm,round(times[arm],1),end,flush=True)
    assert inputs["piece"]==inputs["paired"]and inputs["word"]==inputs["bag"]==inputs["gru"]
    assert all(r["truth"]==inputs["piece"]["truth"]and r["shuffle"]==inputs["piece"]["shuffle"]
               for r in inputs.values())
    if phase=="check":return
    proof=dict(info=details,results=refs,identities=base.keep(p/"items.json",rows,rev),
               lexicon=base.keep(p/"words.json",lex,rev))
    if rev:assert w.read(p/"exam.json")["proof"]==proof
    file=p/(phase+".json")
    if file.exists():assert w.read(file)["proof"]==proof
    else:w.write(file,dict(proof=proof,elapsed=times,seconds=monotonic()-begin))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
