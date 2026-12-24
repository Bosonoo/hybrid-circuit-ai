"""INRUSH, a scalar read-strength test with unchanged frozen inputs."""
from pathlib import Path
import sys
from time import monotonic

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import roledrop_run as trace
from roledrop_run import stage,c,w,data,freeze,readback,fit,tokenizer
import secondpost_run as old

WAYS=("base","sham","normal","four","first")
ARMS=("twice","once","gru")
PREFIX=("clean","hello","other","omit")


def home(h,i):return h/f"v2inrush{i}"


def weights(s,x,g,mass,way,start=False):
    # Only "first" tampers with the write. Gate and evidence remain private.
    if way=="first" and start:g=torch.ones_like(g)
    new,view=c.post.combine(s,x,g)
    if way in ("sham","normal","four"):
        denom={"sham":torch.ones_like(mass),"normal":mass.clamp_min(1.e-6),
               "four":torch.full_like(mass,.25)}[way]
        prior=(s/denom[:,None,None]).clamp(-16,16)
        _,v=c.post.combine(prior,x,g)
        if way=="sham":assert torch.equal(v,view)
        view=v
    return new,view,mass*(1-g)+g


def deck_in(net,chain,tok):
    sets=[]
    for tape in chain:
        msgs=[readback(tok,r[1+int(r[0]==0):-2])for r in tape]
        x,_,f=c.post.encode(msgs,net.lex)
        g,_=net.port.permission(f,None)
        sets.append((net.port.net.hear(x),g))
    assert len(sets)==3
    return sets


def assess(net,posts,meta,mode,way):
    initial,hello,story=posts
    prior=tuple(s.roll(1,0)for s in initial)
    cases={"clean":posts,"other":[prior,*posts],
           "hello":[hello,*posts],"omit":[hello,story]}[mode]
    field=net.port.net.initial(12)
    mass=field.new_zeros(12)
    pulse=field.new_zeros(12,c.RANK)
    receipts=[]
    for k,(x,g)in enumerate(cases):
        s0,drive=field,pulse
        prior_mass=mass
        field,view,mass=weights(s0,x,g,mass,way,k==0)
        p=net.port.net
        signal=c.channels(p,c.propagate(p,view))
        e,z=net.layer.read(signal)
        pulse=net.layer.next(e,pulse)
        assert torch.isfinite(z).all()and torch.isfinite(pulse).all()
        stamp=dict(field=freeze(field.flatten(1)),drive=freeze(pulse),prior=freeze(s0.flatten(1)),
                   before=freeze(drive),raw=freeze(view),deposit=freeze(e))
        receipts.append(stamp)
        if mode=="clean"and way=="base":
            label=("job","hello","story")[k]
            original=meta["marks"][label]
            assert all(original[a]==b for a,b in stamp.items())
            assert meta["results"][label+"_view"]["stamp"]==freeze(z)
    y=torch.tensor(meta["target"])
    r=torch.tensor(meta["rival"])
    d=trace.detail(z,y,r)
    if mode=="clean"and way=="base":assert d==meta["results"]["story_view"]
    return dict(mass=prior_mass.tolist(),gate=g.tolist(),new=w.stamp(receipts),facts=d,
                memory=w.stamp([z["field"]for z in receipts]),trace=freeze(pulse))


def forecast(h,i,reverse):
    ref=trace.site(h,i)
    a0=w.read(ref/"exam.json")["proof"]
    assert a0==w.read(ref/"replay.json")["proof"] and a0["files"]==trace.scripts()
    tok=tokenizer(h)
    arms={}
    for a in ARMS[::-1] if reverse else ARMS:
        data.free(h)
        net,book,extra,settings=stage.load(h,i,a)
        orig=a0["tests"][a]
        deck=stage.cards(tok,book,extra)
        assert settings==orig["author"]and w.stamp(deck)==orig["deck"]
        out={}
        for d in range(3,-1,-1)if reverse else range(4):
            name="return_"+str(d)
            inputs=deck_in(net,deck[name][:-1],tok)
            meta=orig["items"][name]
            by={}
            for prefix in PREFIX:
                group={u:assess(net,inputs,meta,prefix,u)for u in WAYS}
                assert group["base"]==group["sham"]
                assert len({group[k]["memory"]for k in WAYS[:-1]})==1
                by[prefix]=group
            out[name]=dict(target=meta["target"],rival=meta["rival"],history=by)
        assert w.flat(net)==settings["net"]
        arms[a]=dict(author=w.stamp(settings),queries=out)
        print(i,a,"frozen",w.stamp(out),flush=True)
        del net,book,extra
    return dict(exam=w.digest(ref/"exam.json"),replay=w.digest(ref/"replay.json"),arms=arms)


def prior_scores(path,valve,reader,spec,signal,held,arm,reverse):
    saved=old.read(path/(arm+"_exam.json"))["proof"]
    review=old.read(path/(arm+"_replay.json"))
    assert review["exam"]==old.digest(path/(arm+"_exam.json"))
    assert review["signature"]==old.c.SIGN(saved)
    all_rows=[None]*len(held)
    parts=list(old.groups(list(range(len(held))),24))
    for ix in reversed(parts)if reverse else parts:
        rows=[held[j]for j in ix]
        outs={}
        inputs=[signal.pull(post)for post in zip(*(r["messages"]for r in rows),strict=True)]
        # The new question is never used in the above deposits.
        common=[(reader.hear(x),f)for x,_,f in inputs]
        q=signal.pull([s for r in rows for s in r["questions"]])
        label=torch.tensor([signal.table[word]for r in rows for word in r["target"]])
        for way in WAYS:
            state,z=old.m.initial(reader,len(rows),valve.gru)
            mass=state.new_zeros(len(rows))
            gates=[]
            for t,(x,f)in enumerate(common):
                g,z=valve(f,z)
                gates.append(g)
                state,_,mass=weights(state,x,g,mass,way,t==0)
            prev=[old.index(s)for s in (state,z)]
            if way!="first":assert prev==saved["review"][str(ix[0])]
            basis=state.repeat_interleave(3,0)
            rates,_=valve(q[2],z.repeat_interleave(3,0))
            _,look,_=weights(basis,reader.hear(q[0]),rates,mass.repeat_interleave(3),way)
            score=reader.select(look,q[1])
            assert score.isfinite().all()
            hits,ties,_,_=spec.decode(score)
            chosen=score.gather(1,label[:,None])[:,0]
            second=score.scatter(1,label[:,None],float("-inf")).amax(1)
            margins=(chosen-second).reshape(-1,3).tolist()
            answer,clash=hits.reshape(len(rows),3,-1).tolist(),ties.reshape(-1,3).tolist()
            gate=torch.stack(gates,1).tolist()
            scorebook=[]
            for j,key in enumerate(ix):
                if way=="base":
                    assert dict(words=answer[j],ties=clash[j],g=gate[j],q=rates.reshape(-1,3)[j].tolist())==saved["outputs"][key]
                scorebook.append(dict(words=answer[j],ties=clash[j],margin=margins[j],
                                 prior=mass[j].item()))
            outs[way]=scorebook
        assert outs["base"]==outs["sham"]
        for j,key in enumerate(ix):all_rows[key]={k:v[j]for k,v in outs.items()}
    return dict(outputs=all_rows,exam=review["exam"],replay=old.digest(path/(arm+"_replay.json")))


def corrections(h,i,reverse):
    path=old.place(h,i)
    reader,words,spec,_,held,settings=old.setup(h,i)
    assert old.read(path/"settings.json")==settings
    signal=old.m.Signals(held,words)
    out={}
    for a in (("gru","delayed")if reverse else("delayed","gru")):
        v=old.init(i,a)
        rec=old.read(path/(a+".json"))
        assert rec["weights"]==old.digest(path/(a+".npz"))
        assert rec["bank"]==old.stamp(reader)and rec["settings"]==old.digest(path/"settings.json")
        old.word.restore(path/(a+".npz"),v)
        v.eval()
        assert old.stamp(v)==rec["final"]
        out[a]=prior_scores(path,v,reader,spec,signal,held,a,reverse)
        assert old.stamp(v)==rec["final"]and old.stamp(reader)==rec["bank"]
        print(i,a,"edits",w.stamp(out[a]),flush=True)
    return dict(setting=old.digest(path/"settings.json"),arms=out)


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","replay") and i in (1,2,3)
    data.check(h)
    root=home(h,i)
    root.mkdir(exist_ok=True)
    time=monotonic()
    proof=dict(seed=i,source=w.digest(Path(__file__)),threads=torch.get_num_threads(),
               arms=list(ARMS),prefix=list(PREFIX),ways=list(WAYS))
    reverse=phase=="replay"
    for key,fn in ([("corrections",corrections),("forecast",forecast)]if reverse else
                     [("forecast",forecast),("corrections",corrections)]):
        proof[key]=fn(h,i,reverse)
    if reverse:assert proof==w.read(root/"exam.json")["proof"]
    fp=root/(phase+".json")
    if fp.is_file():assert proof==w.read(fp)["proof"]
    else:fit.write(fp,dict(proof=proof,seconds=monotonic()-time))
    print("INRUSH",phase,i,w.stamp(proof),round(monotonic()-time,1),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
