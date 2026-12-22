"""Frozen conservation and contact interventions. No examiner label affects an ordinary write."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import breakover_cases as task
import parenthesisr_exam as prior
from parenthesisr_exam import body,frozen,State,observe

TOL=3.e-6


def transform(gain,aside):
    assert ((gain>=0)&(gain<=1)).all()
    mask=gain>=.5
    a=gain.square()
    soft=a/(a+(1.-gain).square())
    return dict(continuous=gain,cut=gain*mask,binary=mask.float(),smooth=soft,
                displaced=gain*torch.roll(mask,1,dims=1),sham=gain.clone(),
                hold=torch.zeros_like(gain) if aside else gain,decay=gain)


def start(net,n):
    seed=net.empty(n)
    return seed.volts,{m:(seed.values,torch.ones(n,body.ROWS,dtype=torch.float64),
                       torch.zeros_like(seed.values,dtype=torch.float64)) for m in task.MODES}


def pulse(net,live,channel,lines,aside):
    old,arms=live
    x,v=observe(lines)
    z,a=net.sense(x)
    volts=net.pulse(z,channel,old)
    gain=net.rate(z,volts,old)
    pressure=torch.bmm(a[:,:body.ROWS],v)
    updates={}
    for name,step in transform(gain,aside).items():
        current,hold,added=arms[name]
        drive=torch.zeros_like(pressure) if name=="decay" and aside else pressure
        changed=current+step.unsqueeze(2)*(drive-current)
        h=step.double()
        left=hold*(1.-h)
        arrival=added*(1.-h.unsqueeze(2))+h.unsqueeze(2)*drive.double()
        updates[name]=(changed,left,arrival)
    # Normal pathway and shared voltage must agree with the original reader.
    gold=net.tick(x,v,channel,State(old,arms["continuous"][0]))[0]
    assert torch.equal(gold.volts,volts) and torch.equal(gold.values,updates["continuous"][0])
    assert torch.equal(updates["continuous"][0],updates["sham"][0])
    return volts,updates


def deposit(net,rows):
    n=len(rows)
    s=start(net,n)
    begin=[task.source.UNSEEN[(j//2)%len(task.source.UNSEEN)] for j in range(n)]
    for channel,lines in ((body.SELF,[""]*n),(body.OWNER,begin),
              (body.SELF,[task.source.opening(t.history[0]) for t in rows]),
              (body.OWNER,[t.history[1] for t in rows])):
        s=pulse(net,s,channel,lines,False)
    assert all(torch.allclose(v.double(),b,atol=TOL,rtol=0) for v,h,b in s[1].values())
    return s[0],{k:(v,torch.ones_like(h),torch.zeros_like(b)) for k,(v,h,b) in s[1].items()}


def result(data,tags,net,weights,base,state,z,pack,original):
    volts,conditions=state
    m=len(volts)
    b=torch.arange(m)
    read=net.decide(z,frozen.unfold(State(volts,conditions["continuous"][0]),5))
    # The tracked row used for analysis follows the question read,
    # not a label about the sign or location of the right spelling.
    top=read.reshape(m,5,6)[:,2,2:].argmax(1)
    for name,(letters,hold,added) in conditions.items():
        start=base[1][name][0]
        reconstructed=start.double()*hold[:,:,None]+added
        error=(reconstructed-letters.double()).abs().max().item()
        assert error<TOL
        live=State(volts,letters)
        v=torch.bmm(read[:,None,2:],letters.repeat_interleave(5,0)).squeeze(1)
        x=frozen.score(net,weights,**pack,p=read,v=v)
        h=x["hit"]
        retained=hold[b,top]
        stats=frozen.counts(x)
        stats.update(both=int((h[:,0]&h[:,1]).sum()),retained=float(retained.mean()),
             low=int((retained<.5).sum()),nearly_gone=int((retained<.05).sum()),
             negative=int((x["margin"][:,2]<=0).sum()),err=error)
        if name=="continuous" and tags["panel"]!="other":
            old=original[tags["panel"],tags["topic"],tags["step"],tags["commit"]]
            # Reuse exactly the sign and question conventions, including held role errors.
            assert old["output"]==frozen.marker(x) and old["state"]==frozen.identity(live)
        if name=="continuous":
            anchor=h
        assert name!="sham" or torch.equal(anchor,h)
        after=h.all(1)
        before=anchor.all(1)
        pa=after[::2]&after[1::2]
        pb=before[::2]&before[1::2]
        data["outcomes"].append(dict(**tags,mode=name,**stats,repair=int((pa&~pb).sum()),
                           spoil=int((pb&~pa).sum())))
        if tags["panel"]=="other" and tags["topic"]=="person" and tags["step"]==8:
            for j in range(m):
                data["items"].append(dict(arm=net.arm,mode=name,j=j,selected=int(top[j]),
                    hold=float(retained[j]),margin=float(x["margin"][j,2]),
                    score=sum(int(c)<<k for k,c in enumerate(h[j].tolist())),
                    looks=sum(int(c)<<k for k,c in enumerate(x["look"][j].tolist()))))


def panel(data,net,head,w,original,deck,reverse):
    rows=task.held(deck)
    ref={(r["panel"],r["topic"],r["step"],r["commit"]):r
                 for r in original["conditions"] if not r["erased"]}
    base=deposit(net,rows)
    assert frozen.identity(State(base[0],base[1]["continuous"][0]))==frozen.identity(frozen.state(net,rows))
    z=frozen.sense(net,rows)
    bundle=frozen.bundle(net,head,rows)
    def review(live,topic,n,commit=-1,values=bundle):
        tags=dict(arm=net.arm,panel=deck,topic=topic,step=n,commit=commit)
        result(data,tags,net,w,base,live,z,values,ref)
    review(base,"start",0)
    order=lambda seq:seq[::-1] if reverse else seq
    for subject in order(task.TOPICS):
        s=base
        for n in range(1,max(task.times(deck))+1):
            texts=[task.line(deck,j,n,subject) for j in range(len(rows))]
            s=pulse(net,s,body.OWNER,texts,True)
            if n in task.times(deck):
                review(s,subject,n)
            if deck!="warm" and n==8:
                for k in order((0,1)):
                    next_rows=task.later(deck,k)
                    late=pulse(net,s,body.OWNER,[r.history[-1] for r in next_rows],False)
                    assert all(a.questions==b.questions for a,b in zip(next_rows,rows,strict=True))
                    review(late,subject,9,k,frozen.bundle(net,head,next_rows))


def decide(records):
    t={(r["arm"],r["panel"],r["mode"],r["topic"],r["step"],r["commit"]):r for r in records}
    out=[]
    for a in task.ARMS:
        def row(m="cut",n=8,q="person",panel="other",c=-1):
            return t[a,panel,m,q,n,c]
        base=row("continuous")["pairs"]
        hit=row()["pairs"]
        diff=hit-base
        link=hit-row("displaced")["pairs"]
        cost=max(row("continuous",0,"start",p)["pairs"]-row("cut",0,"start",p)["pairs"]
                 for p in ("warm","same"))
        stale=max(row(n=n)["stale"] for n in task.STEPS[1:])
        worse=max(row(n=n)["stale"]-row("continuous",n)["stale"] for n in task.STEPS[1:])
        both=min(row(n=9,c=c)["both"] for c in (0,1))
        proposal=min(row(n=9,c=c)["proposal"] for c in (0,1))
        raw=int(diff>=32 and link>=16 and cost<=4 and worse<=2 and min(both,proposal)>=224)
        side=min(row(q=q)["pairs"] for q in ("novel","object"))
        passed=int(raw and min(hit,row(n=1)["pairs"])>=112 and side>=96 and stale<=2)
        out.append(dict(arm=a,main=int(a=="shared"),plain=base,cut=hit,
            more=diff,over_displaced=link,old_lost=cost,stale=stale,increase=worse,both=both,
            proposal=proposal,side=side,signal=raw,passed=passed))
    return out
