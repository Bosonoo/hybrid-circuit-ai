"""Teach two new names, interleave 32 other lessons, change one and restart.
Branch queries read copies of the live state. No query answers enter the main stream.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import action_eval as ae
import assembly
import checkpoint as ck
from colour import Dye,preference,voltage
import colour_world as env
import contract as io
from evaluate import fingerprint
from interleave import transform
import linger
import paper_window as w
import surface as ui
from teach_words import printed
from trainer import now
from visit_full import write,read,fp,transform_random
import word_world as words

ORIGINS=(11050021,11070021)
N=32
CHALLENGE=32
TIME=words.FRAMES+128
CORE_FILES=("colour_life","colour","colour_world","word_contact","word_power","paper_window",
            "visit_full","contract","linger","surface","core","residual")


def curriculum(origin,n=N):
    a,b=env.names(origin,n)
    # Other pairs get precisely the same intervening lessons in both histories.
    needles=set(a+b)
    rng=np.random.default_rng(origin+51757)
    values=np.stack([rng.permutation([-1.,1.]*(CHALLENGE//2)) for i in range(n)]).T.copy()
    cards=[]
    for j in range(CHALLENGE):
        distract=[]
        while len(distract)<n:
            name="".join(rng.choice(list("bcdfghklmnprstvwxz" if t%2==0 else "aeiou")) for t in range(6))
            if name not in needles:
                needles.add(name)
                distract.append(name)
        cards.append(distract)
    assert len(needles)==n*(2+CHALLENGE) and (values.sum(0)==0).all()
    return (a,b),cards,values


def question(pad,origin,correct,n=N):
    a,b=env.names(origin,n)
    lines=["Click "+q+"." for q in a+b]
    sheet=transform(words.sheet(pad,lines,origin+2018),env.tile2)
    prompt=lines[:n]*2+lines[n:]*2
    _,_,sign,_=env.pictures(pad,origin,n)
    desired=-sign if correct else sign.clone()
    task=env.layout(origin,n,desired,"base")
    if not correct:
        # A and B point at opposite colours before the correction.
        # Only the evaluator changes. Both images and initial bodies match.
        new=task.screen.target.clone()
        new[2*n:]=new[2*n:].flip(1)
        desired[2*n:]*=-1
        task=task._replace(screen=task.screen._replace(target=new))
    task=task._replace(role=torch.full_like(task.role,ui.SINGLE))
    assert torch.equal(task.screen.light,task.screen.light.roll(n,0))
    pairs=task.screen.target.reshape(2,2,n,2,2)
    assert torch.equal(pairs,pairs.flip(1,3))
    assert torch.equal(pairs[0],pairs[1] if correct else pairs[1].flip(2))
    return sheet,prompt,task,sign,desired


def optical(pad,tape,expected):
    audit=printed(pad,tape)
    for item,line in zip(audit,expected,strict=True):
        item.update(shown=line,read=line==item["heard"] and item["end"]==1)
        item["event"]=any(item[k] for k in ("motion","buttons","keys","applied"))
    return audit


def totals(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in
           ("complete","hit","effect","selected","required_read","all_read","event","down","proposed",
            "wrong","wrong_applied","other","early","stuck","drift")},
           first=dict(Counter(r["first"] for r in rows if r["first"])))


def scores(rows):
    n=len(rows)//4
    ok=[r["complete"] for r in rows]
    names=[totals(rows[:n*2]),totals(rows[2*n:])]
    both=sum(x and y for x,y in zip(ok[:2*n],ok[2*n:]))
    together=sum(all(t) for t in zip(*[ok[i*n:(i+1)*n] for i in range(4)]))
    s=totals(rows)
    clean=not any(s[k] for k in ("wrong","wrong_applied","other","early","stuck","event","drift"))
    return dict(**s,names=names,both=both,opposites=together,
                screen=bool(clean and all(q["complete"]>=.90*q["n"] for q in names)))


class Probe:
    def __init__(self,net,pad,screen,task):
        self.net=net
        self.pad=pad
        self.reader=w.Loop(net,pad,screen)
        self.hand=linger.Loop(net,task)

    def ask(self,state,query):
        screen,prompt,task,sign,desired=query
        before=w.initial(self.net,screen,state)
        assert before.live is state.live and before.body is state.body
        q,tape=self.reader.run(screen,before,words.FRAMES)
        focus=preference(q.live)
        start=ui.start(self.net,task,q)
        assert start.live is q.live and start.body is q.body
        trace=self.hand.run(task,start,128)
        final=io.detach(self.hand.state,True)
        return dict(tape=tape,focus=focus,state=tuple(final),trajectory=tuple(trace))

    def report(self,folder,origin,key,query,prior,out,lessons,touches,start_links):
        screen,prompt,task,sign,desired=query
        reads=optical(self.pad,out["tape"],prompt)
        trace=ui.Record(*out["trajectory"])
        final=ui.Stage(*out["state"])
        acts=ae.analyse(task,trace,0)
        landed=trace.hit[:,:100].any(1)
        alt=((trace.pos-task.screen.target[:,1,None]).norm(dim=2)<=1.5)&trace.raw.bool()
        drift=(final.live.charges.links!=start_links).flatten(1).any(1)
        drift|=(final.live.slow!=prior.live.slow).flatten(1).any(1)
        rows=[]
        data=torch.stack((out["focus"],desired,landed,alt.any(1),touches,drift),1).cpu().tolist()
        for i,(r,readout,x) in enumerate(zip(acts,reads,data,strict=True)):
            f,want,hit,other,touch,shift=x
            core=lessons[:2]+lessons[2+CHALLENGE:]
            required=readout["read"] and all(z[i]["read"] for z in core)
            all_read=readout["read"] and all(z[i]["read"] for z in lessons)
            event=bool(touch or readout["event"] or any(z[i]["event"] for z in lessons))
            correct=bool(hit and r["ok"] and not other)
            complete=bool(correct and required and not event and not shift)
            first=("teaching_event" if event else "print" if not required else "drift" if shift else
                   "binding" if not correct and f*want<=0 else "other" if other else
                   None if correct else r["first_failure"] or "execution")
            rows.append(dict(index=i,layout=i%N,history=(i//N)%2,word=i//(2*N),
                focus=f,expected=want,complete=complete,hit=bool(hit),effect=correct,selected=f*want>0,
                required_read=required,all_read=all_read,event=event,other=bool(other),
                wrong=r["wrong"],wrong_applied=r["wrong_applied"],early=r["early"],
                proposed=bool(r["proposed_ticks"]),down=bool(r["down"]),stuck=r["held_after"],
                drift=bool(shift),first=first,reading=readout,action=r))
        result=scores(rows)
        item=dict(seed=self.net.core.seed,origin=origin,layouts=N,phase=key,
            lessons=len(lessons),ticks=(words.FRAMES+1)*len(lessons)+TIME,
            fingerprint=fingerprint(task.screen),summary=result,rows=rows,
            energy=float(voltage(prior.live).norm(dim=1).mean()))
        ck.record(folder/f"life_{origin}_{key}.json",item)
        print(origin,key,"completed A,B",*[q["complete"] for q in result["names"]],
              "hits",result["hit"],"other/early/events",result["other"],result["early"],result["event"],
              "first",result["first"],flush=True)


def session(probe,folder,origin,stamp,checkpoint,save=False,neutral=False):
    net,pad=probe.net,probe.pad
    pre=question(pad,origin,False)
    post=question(pad,origin,True)
    assert torch.equal(pre[2].screen.light,post[2].screen.light)
    assert torch.equal(pre[0].frame,post[0].frame)
    (a,b),distractions,colours=curriculum(origin)
    state=ui.start(net,pre[2])
    links=state.live.charges.links.clone()
    sign=pre[3]
    taps=torch.zeros(4*N,dtype=torch.bool,device=pad.device)
    lessons=[]
    def measure(key,query,save_here=False):
        if save_here:
            meta=dict(seed=net.core.seed,device=str(pad.device),checkpoint=checkpoint,digest=fp(checkpoint),
              origin=origin,stamp=stamp,sources=ck.source(),os_input=False,lessons=len(lessons),
              ticks=len(lessons)*(words.FRAMES+1))
            marker=write(folder,"interrupted",dict(meta=meta,state=state,random=ck.rng(pad.device)))
        out=probe.ask(state,query)
        if save_here:
            continuous=write(folder,"continuous",dict(marker=marker,output=out,random=ck.rng(pad.device)))
            ck.record(folder/"resume_index.json",dict(marker=marker,expected=continuous,at=meta["ticks"],
                      held=int(state.body.keys.sum()+state.body.buttons.sum()),after=TIME))
        probe.report(folder,origin,"neutral_"+key if neutral else key,query,state,out,lessons,taps,links)
    if not neutral:
        measure("before",pre)
    supplied=[a,b]+distractions+[a]
    for j,names in enumerate(supplied):
        label=[name+"." for name in names]
        sheet=transform(words.sheet(pad,label,origin+1009*j),env.tile4)
        current=w.initial(net,sheet,state)
        assert current.live is state.live and current.body is state.body
        state,tape=probe.reader.run(sheet,current,words.FRAMES)
        audit=optical(pad,tape,label*4)
        lessons.append(audit)
        if j==0:
            colour=sign
        elif j==1 or j==len(supplied)-1:
            colour=-sign
        else:
            t=torch.as_tensor(colours[j-2],device=pad.device,dtype=sign.dtype)
            colour=env.tile4(t)*(0. if neutral else 1.)
        obs=env.teach(state.body,colour)
        out,live,_=net.tick(obs,state.live)
        raw=io.propose(out,state.body)
        taps|=raw.move|raw.buttons.bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0.)
        state=state._replace(live=live,body=io.apply(state.body,raw))
        if j==1 and not neutral:
            measure("immediate",pre)
        if j==1+CHALLENGE:
            measure("delay",pre)
    measure("correction",post,save and not neutral)
    ck.record(folder/f"lessons_{origin}_{int(neutral)}.json",dict(lessons=lessons,
               signs=sign.tolist(),neutral=neutral,intervening=colours.tolist()))


@torch.no_grad()
def resume(folder,marker,device):
    doc=read(marker,device)
    m=doc["meta"]
    assert not m["os_input"] and m["device"]==device and m["digest"]==fp(m["checkpoint"])
    net,d=assembly.load(m["checkpoint"],device)
    assert d["stamp"]==m["stamp"]
    src=ck.source()
    for name in CORE_FILES:
        k=name+".py"
        assert src[k]==m["sources"][k],k
    pad=w.Pad(device)
    query=question(pad,m["origin"],True)
    probe=Probe(net,pad,query[0],query[2])
    ck.restore(transform_random(doc["random"]),device)
    out=probe.ask(doc["state"],query)
    final=ck.rng(device)
    # The comparator loads the continuous run only after every new event.
    ref=read(ck.reference(ck.locate(marker).with_name("continuous.pt")),device)
    assert ref["marker"]==marker
    gaps={k:ck.differences(x,ref["output"][k]) for k,x in out.items()}
    gaps["rng"]=ck.differences(final,transform_random(ref["random"]))
    result=dict(at=m["ticks"],ticks=TIME,histories=len(out["tape"]),gaps=gaps,passed=max(gaps.values())==0.)
    ck.record(folder/"life_replay.json",result)
    print(result,flush=True)
    assert result["passed"]


@torch.no_grad()
def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        resume(folder,a.resume,a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Dye)
    pad=w.Pad(a.device)
    ck.record(folder/"settings.json",dict(device=a.device,origins=a.origins,seed=net.core.seed,
        checkpoint=a.checkpoint,os_input=False,at=now(),usd=0,sources=ck.source(),save=a.save,
        streams=4*N,lessons=CHALLENGE+3,dimensions=net.dimensions(net.initial(1))))
    trial=question(pad,a.origins[0],False)
    probe=Probe(net,pad,trial[0],trial[2])
    for i,origin in enumerate(a.origins):
        session(probe,folder,origin,d["stamp"],a.checkpoint,save=a.save and i==0)
    if not a.skip_neutral:
        session(probe,folder,a.origins[0],d["stamp"],a.checkpoint,neutral=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint")
    group.add_argument("--resume")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--skip-neutral",action="store_true")
    cli.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    main(cli.parse_args())
