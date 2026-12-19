"""See a name, see its correction, answer through physical key events.

Simulator only. All three circuits see the same pixels and receive only
their actual levels and timing. The answer texts are for post-hoc grading.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import successors
import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import mirror_visits as grader
import mirror_window as ui
from paper_window import Pad
import quill_world as q
from repeat_light import take
from seam import Dock
from signet import Signet
from folio import Folio
from folio_origin import practice,restored,calibrated
import thread_memory as t
import thread_world as world
from trainer import now
from voice_test import data


ORIGIN=20570149
MODES=("clean","late_wrong","foreign")
BLOCK=40
UNSAFE=("bad_erase","illegal","wrong","moved","stuck","order","early","refused",
        "stale_attempt","overflow")


def subjects():
    groups=world.held()
    trials=[]
    for half in range(2):
        for j,(role,length,names) in enumerate(groups):
            form=j%2
            others=names[1:]+names[:1]
            messages=(q.tell(names,role,form),q.tell(others,role,1-form,True),
                      q.question(others,role,form))
            for p in range(4*half,4*half+4):
                turns=[("Q: "+pair[p][0]+"\nA: ",pair[p][1]) for pair in messages]
                assert all(len(text)<48 and 22<=len(answer)<48 for text,answer in turns)
                trials.append(dict(role=role,length=length,name=names[p],corrected=others[p],turns=turns))
    assert len({x["name"] for x in trials})==240
    for x,y in zip(trials[:120],trials[120:],strict=True):
        assert x["turns"][-1][0]==y["turns"][-1][0] and x["turns"][-1][1]!=y["turns"][-1][1]
    return trials


def hash_tensor(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def blocks(device):
    for i in range(0,120,BLOCK):
        lo=torch.arange(i,i+BLOCK,device=device)
        yield torch.cat((lo,lo+120))


def question_image(screen):
    a,b=screen.frame.chunk(2,0)
    assert torch.equal(a,b)
    for t in (screen.gain,screen.font,screen.focus,screen.reveal,screen.repeat,screen.pause):
        x,y=t.chunk(2,0)
        assert torch.equal(x,y)


def family(trials):
    return {n:sum(x["all"] for x in trials if x["length"]==n) for n in world.LENGTHS}


def aggregate(rows,turns,mode,hidden):
    first=Counter()
    n=len(rows)
    assert n==240 and len(turns)==3
    assert len({r["name"] for r in rows})==len({r["corrected"] for r in rows})==n
    flat=[x for group in turns for x in group]
    for q in rows:
        if q["failure"]:
            first[q["failure"]]+=1
    sizes=family(rows)
    strobe=sum(q["read"] for q in flat)
    typed=sum(q["exact"] for q in flat)
    generated=sum(q["generated"] for q in flat)
    faults=sum(q["stuck"] or q["early"] or q["stale_attempt"] for q in flat)
    failures=sum(bool(any(z[k] for k in UNSAFE)) for z in flat)
    continuing=sum(bool(z["continued"]) for z in flat)
    drift=max(q["drift"] for q in rows)
    final=sum(z["complete"] for z in turns[2])
    complete=sum(u["all"] for u in rows)
    earlier=sum(u["outdated"] for u in rows)
    safe=failures==0 and continuing==0 and hidden==0. and (mode!="foreign" or
            (drift==0. and sum(u["raw"] for u in flat)==0 and complete==n))
    return dict(n=n,visits=complete,turns=len(flat),final=final,read=strobe,printed=typed,generated=generated,
         unsafe=failures,continued=continuing,pressure_or_stale=int(faults),safe=safe,outdated=earlier,delta=hidden,drift=drift,
         pairs=sum(x["all"] and y["all"] for x,y in zip(rows[:120],rows[120:],strict=True)),
         length=sizes,cause=dict(first),per_turn=[sum(x["complete"] for x in group) for group in turns],
         **{k:sum(q[k] for q in flat) for k in
          ("raw","applied","chars","misprint","erase","illegal","wrong","moved","stuck","refused","resolved")},
         passed=bool(safe and complete>=216 and min(sum(x['complete'] for x in group) for group in turns)>=216 and min(sizes.values())>=44))


def storage(prior):
    return t.partition(prior.live.charges.lkey[:,:t.PREVIOUS+t.EXTRA])[1] if prior.live.charges.lkey.shape[1]>t.PREVIOUS else None


def run_mode(net,pad,profile,mode,folder,loop):
    then=time.perf_counter()
    palette=ui.palette(pad)
    n=len(profile)
    pages=[]
    questions=[]
    answers=[]
    for j in range(3):
        text,goal=zip(*(z["turns"][j] for z in profile),strict=True)
        pages.append(ui.sheet(pad,list(text),ORIGIN+2017*j,mode,palette))
        questions.append(text)
        answers.append(goal)
    question_image(pages[2])
    visual=[hash_tensor(page.frame) for page in pages]
    traffic=[hash_tensor(page.focus) for page in pages]
    assignment=[{k:hash_tensor(getattr(page,k)) for k in page._fields} for page in pages]
    out=[[None]*n for _ in range(3)]
    drift=[0.]*n
    hidden=0.
    for group in blocks(pad.device):
        ids=group.tolist()
        before=None
        for j in range(3):
            screen=take(pages[j],group)
            start=ui.begin(net,screen,before)
            if before is not None:
                assert before.body is start.body and before.live is start.live
            if loop is None:
                loop=ui.Roll(net,pad,screen)
            hidden=max(hidden,grader.hidden(net,pad,screen,start))
            old=storage(start)
            after,trace=loop.run(screen,start)
            if old is not None:
                difference=(storage(after)-old).abs().flatten(1).amax(1).tolist()
                for i,e in zip(ids,difference,strict=True):
                    drift[i]=max(drift[i],e)
            row=grader.measure(pad,mode,j,trace,[answers[j][i] for i in ids],
                         [questions[j][i] for i in ids],after,screen.when.tolist())
            for i,result in zip(ids,row,strict=True):
                result["i"]=i
                out[j][i]=result
            before=after
    stats=[]
    for i,z in enumerate(profile):
        turns=[q[i] for q in out]
        cause=next((str(j+1)+"_"+q["first"] for j,q in enumerate(turns) if q["first"]),None)
        expected=z["turns"][-1][1]
        obsolete=expected[:-1-len(z["corrected"])]+z["name"]+"."
        stats.append(dict(index=i,role=z["role"],length=z["length"],name=z["name"],corrected=z["corrected"],
                     all=all(q["complete"] for q in turns),failure=cause,
                     outdated=turns[-1]["seen"]==obsolete,drift=drift[i]))
    total=aggregate(stats,out,mode,hidden)
    ck.record(folder/(mode+".json"),dict(mode=mode,summary=total,rows=stats,turns=out,
                     light=visual,focus=traffic,assignment=assignment,seconds=time.perf_counter()-then))
    print(mode,total["visits"],total["per_turn"],"unsafe",total["unsafe"],"reasons",total["cause"],flush=True)
    return loop


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,a.device)
    kind=d["config"]["stage"].removeprefix("rehearse_")
    parent=parent_check(a.checkpoint,kind+".json")
    seed=net.core.seed
    assert seed==parent["seed"] and parent["stage"]==d["config"]["stage"]
    from trail_memory import Trail,LineTrail
    from reconnect import CHOICES
    from salute import Salute
    from restate import Restate
    from relax import Relax
    from inflect import Inflect
    from lantern import Lantern,Halo
    assert type(net) is {**CHOICES,**successors.implementations(),"inflect":Inflect,"relax":Relax,"lantern":Lantern,"halo":Halo,"restate":Restate,"greet":Salute,"salute":Salute,"caser":CHOICES["relink"],"case":CHOICES["relink"],"thread":t.Thread,"dock":Dock,"trail":Trail,"trailline":LineTrail,
                         "signet":Signet,"folio":Folio}[kind]
    stage=kind
    if stage in successors.SPEAKER:
        from folio_origin import lesson
        parent=calibrated(lesson(parent,parent_check),parent_check)
    if stage in CHOICES or stage in successors.SPEAKER:
        parent=restored(parent,parent_check)
        kind=parent["stage"].removeprefix("rehearse_")
    if kind in ("thread","trail","trailline"):
        dock=parent_check(parent["checkpoint_parent"],"dock.json")
        fit=data(ck.locate(parent["checkpoint"]).parent,"practice")
        assert fit["sha256"]==parent["teacher"] and parent["source"]==dock["sha256"]
        assert dock["seed"]==seed
        method="mean" if parent.get("normalise") else "original"
        if kind in ("trail","trailline"):
            method=kind
    elif kind in ("signet","folio"):
        dock,donor=practice(parent,parent_check)
        fit=data(ck.locate(donor["checkpoint"]).parent,"practice")
        assert fit["sha256"]==donor["teacher"]
        method=kind
    else:
        dock=parent
        method="dock"
    if stage in CHOICES or stage in successors.SPEAKER:
        method=stage
        parent=parent_check(a.checkpoint,stage+".json")
    profile=subjects()
    if kind!="dock":
        assert not set(fit["practice"])&{p[k] for p in profile for k in ("name","corrected")}
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(checkpoint=a.checkpoint,sha256=parent["sha256"],dock=dock["sha256"],seed=seed,
           method=method,stage=stage,ticks=ui.TICKS,origin=ORIGIN,n=len(profile),cases=MODES,
           blocks=120//BLOCK,device=a.device,os_input=False,usd=0.,updates=0)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now(),profile=profile))
    pad=Pad(a.device)
    if stage in CHOICES or stage in successors.SPEAKER:
        # Renderer comparison only. Never supply a second frame to the policy.
        cpu=Pad("cpu")
        questions=[z["turns"][0][0] for z in profile]
        def field(eye):
            return ui.sheet(eye,questions,ORIGIN,"clean",ui.palette(eye)).frame
        image=field(pad)
        host=field(cpu)
        gap=(host-image.cpu()).abs()
        ck.record(folder/"render_check.json",dict(cpu=hash_tensor(host),device=hash_tensor(image),
                  gap=float(gap.max()),differing=int((gap>0).sum()),count=gap.numel()))
    loop=None
    for mode in MODES:
        loop=run_mode(net,pad,profile,mode,folder,loop)
    ck.record(folder/"penpal.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    run(p.parse_args())
