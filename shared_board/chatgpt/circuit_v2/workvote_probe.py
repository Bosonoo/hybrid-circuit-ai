"""WORKVOTE. Intervene on one emitted spelling vote only. No targets or labels."""
import torch
import workvoice_probe as p
from workvoice_probe import actor,lab,base,ink,b,seal,older

BASIC=("base","sham","normal","four","clear","once")


def prior(s):
    v=s.detected[:,3:older.ORIGINAL].reshape(-1,b.V+1,b.V)
    m=s.author[:,b.RANK]
    assert v.shape==(1,132,131) and 0<=float(m[0])<=1.00001
    return v.clone(),m.clone()


def current(net,post,old,out,other=None):
    spec=net.readout
    age,feat,_=torch.from_numpy(post.lag[None]).split((b.V,512,3),1)
    now=spec.net.hear(torch.from_numpy(post.contacts[None]))
    g,_=spec.permission(feat,None)
    saved,mass=prior(old)
    assert torch.equal(g,out.detected[:,2])
    data={}
    for mode in BASIC+(("other",)if other is not None else()):
        field,m=(other if mode=="other"else(saved,mass))
        if mode=="sham":field=field.clone()
        if mode in ("normal","once","other"):
            field=(field/m.clamp_min(1e-6)[:,None,None]).clamp(-16,16)
        if mode=="four":field=(field*4).clamp(-16,16)
        if mode=="clear":field=torch.zeros_like(field)
        store,view=b.post.combine(field,now,g)
        vote=spec.net.select(view,age,one=mode=="once").softmax(1)
        assert torch.isfinite(vote).all()
        if mode in ("base","sham"):
            assert torch.equal(store.flatten(1),out.detected[:,3:older.ORIGINAL])
            assert torch.equal(vote,out.evidence)
        data[mode]=vote
    return data,dict(mass=float(mass),power=float(saved.abs().amax()),
                     gate=float(g),prior=seal(saved,mass),incoming=seal(now,age))


def speak(net,start,values,reverse):
    # These are disjoint continuations of a stored state. No previous
    # branch's answer, target, word list or history enters generation.
    before=seal(*start)
    logits={}
    records={}
    for mode in reversed(tuple(values)) if reverse else values:
        s=start._replace(evidence=values[mode])
        voltage,_,_=net.readout.currents(s.output,s.detected,s.evidence,s.onset,s.pending)
        first=voltage.masked_fill(~net.mask,-torch.inf)
        r=p.generate(net,s,False)
        assert r["first"]==seal(voltage) and r["ids"][0]==int(first.argmax())
        assert before==seal(*start)
        logits[mode]=first
        records[mode]=r
    assert records["base"]==records["sham"]
    return records,logits,before


def fork(net,t,pane,atlas,cfg,question,other,reverse):
    t,d=lab.between(net,t,pane,atlas,cfg,question)
    work,glass,item,decision,_=p.see(net,t,d,atlas)
    out=base.welcome(net,work,item,glass)
    mode=int(decision.argmax())
    candidate=actor.consider(net,t,work._replace(speech=out),actor.c.centres(d.frame()))if mode==1 else t
    turn=int(mode==1 and candidate.desire>.5)
    marks=dict(mode=mode,turn=turn,active=int(mode==1 and not turn),
        heard=lab.w.stamp(item.pieces),actual=int(ink.equal(item,net.sensor.encode(question))))
    votes,extra=current(net,item,work.speech,out,other)
    records,scores,org=speak(net,out,votes,reverse)
    return dict(**marks,**extra,start=org,states=seal(out.detected,out.author,out.pending),
                preference=float(out.detected[0,0])),records,votes,scores
