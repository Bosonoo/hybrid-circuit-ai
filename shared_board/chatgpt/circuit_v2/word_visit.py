"""V2FULL. Printing the instruction is part of the same visit as reading,
key consequences, correction, eight mouse tasks and the delayed question.
The scorer receives desired actions. The transition only receives light,
timing and body feedback. All data stay in simulation.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import action_eval as ae
import assembly
import checkpoint as ck
import contract as io
import echo_test
import echo_world as e
import histories
import joint_visit as joint
from word_contact import Instructions,unpack
import word_world as words
from teach_words import printed
from word_eval import intervene
import word_eval
import linger
import paper_window as w
import read_reply as rr
import surface as ui
from visit_full import (fp,read,write,score,transform_random,RESUME,TOTAL)


ORIGINS=dict(held=joint.ORIGINS,hard=(8680037,8790037,8860037))
STYLES=joint.STYLES
START=joint.START
EXTRA=("word_visit","word_contact","word_world","word_eval","word_power",
       "key_phase","tile_eye","teach_words")
DURATION=START+3*TOTAL+8*(words.FRAMES+128)


def neutral(task):
    visible=.5+.31*(2.*words.stripes(task.role.device)-1.)
    cue=torch.stack((visible,torch.full_like(visible,.5)))
    return task._replace(cue=cue.unsqueeze(0).expand(len(task.role),-1,-1,-1).clone())


def lesson_text(task,origin,split,arm):
    table=words.HELD if split=="held" else words.HARD
    role=torch.where(task.condition==ui.PREVIEW,0,task.role).tolist()
    n=len(role)//2
    assert role[:n]==role[n:]
    rng=np.random.default_rng(origin+17633)
    offset=1 if arm=="rotated" else 0
    query=[str(rng.choice(table[(k+offset)%4])) for k in role[:n]]
    return query*2,role


def request(net,pad,loop,state,task,origin,split,arm):
    text,roles=lesson_text(task,origin,split,arm)
    card=words.sheet(pad,text,origin)
    before=w.initial(net,card,state)
    assert before.live is state.live and before.body is state.body
    state,tape=loop.run(card,before,words.FRAMES)
    if arm=="silent":
        state=intervene(state,"erase",len(text)//2)
    seen=printed(pad,tape)
    trace,_,_,ready,_=unpack(state.live.retina)
    scores=net.retina.evidence(trace)
    choice=scores.argmax(1).tolist()
    scores=scores.tolist()
    done=ready[:,0].tolist()
    drift=(before.live.charges.links!=state.live.charges.links).flatten(1).sum(1).tolist()
    for i,(row,phrase,k) in enumerate(zip(seen,text,roles)):
        dirty=any(row[x] for x in ("keys","motion","buttons","applied"))
        read=bool(row["end"]==1 and row["heard"]==phrase)
        row.update(shown=phrase,read=read,role=ui.ROLES[k],ready=bool(done[i]),
                   choice=ui.ROLES[choice[i]],logits=scores[i],touched=drift[i],
                   read_violation=dirty,selected=bool(done[i] and choice[i]==k),
                   first=("device" if dirty else "optics" if not read else "memory" if drift[i]
                          else "incomplete" if not done[i] else None))
    return state,seen


def include_requests(summary,requests,gestures):
    # Keep the original score for the physical outcomes separately.
    entries=[r for row in requests for r in row]
    n=summary["n"]
    whole=np.array(summary["complete_mask"],dtype=bool)
    first=summary["first"]
    for t,(reading,results) in enumerate(zip(requests,gestures),2):
        for i,(r,h) in enumerate(zip(reading,results)):
            fail=r["first"]
            if not fail and not r["selected"] and not h["ok"]:
                fail="meaning"
            if fail:
                whole[i]=False
                if not first[i] or t<=first[i][0]:
                    first[i]=[t,"request_"+fail]
    details=dict(n=len(entries),different=len(set(r["shown"] for r in entries)),
                 **{k:sum(r[k] for r in entries) for k in
                    ("read","ready","selected","touched","keys","motion","buttons","applied","read_violation")})
    ok=bool(summary["passed"] and whole.mean()>=.9 and details["touched"]==0
            and details["read_violation"]==0)
    summary.update(requests=details,without_read_test=summary["complete"],complete=int(whole.sum()),
                   complete_mask=whole.astype(int).tolist(),passed=ok,
                   pairs=int((whole[:n//2]&whole[n//2:]).sum()))
    return summary


@torch.no_grad()
def run(net,d,checkpoint,folder,origin,style,arm="base",device="cuda",save=False,split="held"):
    lesson=rr.conversation()
    n=len(lesson[0][0])
    rng=np.random.default_rng(origin+2079)
    order=np.stack([rng.permutation(8) for _ in range(n//2)])
    pad=w.Pad(device)
    task=e.make(pad,origin,style,"sham" if arm=="sham" else "learned")
    state,calibration=e.Bench(net,pad,task).run(task)
    stats=e.grade(task,state,calibration)
    mask=joint.acceptance(task,calibration)
    assert stats["complete"]==int(mask.sum())
    ink=state.live.recent.clone()
    joint.prepare(pad,style)
    loop=None
    action=None
    turns=[]
    gestures=[]
    requests=[]
    for j,(inputs,expected) in enumerate(lesson):
        if j==2:
            for turn in range(8):
                task=neutral(histories.matched(origin+230003,order,turn,device))
                state,reading=request(net,pad,loop,state,task,origin+30000+turn*1009,split,arm)
                requests.append(reading)
                if action is None:
                    action=linger.Loop(net,task)
                before=ui.start(net,task,state)
                assert before.live is state.live and before.body is state.body
                trace=action.run(task,before,128)
                state=io.detach(action.state,True)
                gestures.append(ae.analyse(task,trace,0))
            state=rr.effect(net,state,arm)
            if arm=="exchanged":
                expected=expected[n//2:]+expected[:n//2]
            if arm=="erased":
                expected=["I don't know."]*n
        screen=pad.image(inputs,origin+10000*j)
        if loop is None:
            loop=w.Loop(net,pad,screen)
        before=w.initial(net,screen,state)
        if j==2 and save:
            midway,prefix=loop.run(screen,before,RESUME)
            meta=dict(origin=origin,arm=arm,checkpoint=checkpoint,digest=fp(checkpoint),
                      stamp=d["stamp"],seed=net.core.seed,os_input=False,
                      ticks=DURATION-TOTAL+RESUME,device=device,style=style,source=ck.source())
            marker=write(folder,"interrupted",dict(meta=meta,state=midway,screen=screen,
                        random=ck.rng(device),prefix=prefix))
            state,tape=loop.run(screen,midway,TOTAL-RESUME)
            expect=write(folder,"continuous",dict(marker=marker,meta=meta,state=state,
                          tape=tape,random=ck.rng(device)))
            ck.record(folder/"resume_index.json",dict(marker=marker,expected=expect,
                    at=meta["ticks"],held=int(midway.body.keys.sum()+midway.body.buttons.sum()),
                    reading=int(prefix[:,-1,2].sum())))
            h=torch.cat((prefix,tape),1)
        else:
            state,h=loop.run(screen,before,TOTAL)
        scores=rr.analyse(pad,h,inputs,expected)
        for i,r in enumerate(scores):
            r["x"],r["y"]=map(float,before.body.cursor[i].tolist())
        turns.append(scores)
    drift=float((state.live.recent-ink).abs().amax())
    scores=joint.aggregate(score(turns,gestures),turns,gestures,mask,stats,drift,arm)
    include_requests(scores,requests,gestures)
    ck.record(folder/f"visit_{origin}_{arm}.json",dict(origin=origin,arm=arm,seed=net.core.seed,
            style=style,ticks=DURATION,summary=scores,turns=turns,requests=requests,gestures=gestures,
            split=split,order=order.tolist()))
    a=scores["hand"]
    lang=scores["language"]["turns"][-1]
    print(origin,style,arm,"requests",scores["requests"],"complete",scores["complete"],"pairs",scores["pairs"],
          "final read/typed/complete",lang["seen"],lang["typed"],lang["complete"],
          "hand lost",scores["failed_hand"],"early/stuck/wrong",a["early"],a["stuck"],a["wrong"],
          "pass",scores["passed"],flush=True)


def resume(folder,marker,device):
    m=read(marker,device)["meta"]
    srcs=ck.source()
    for src in EXTRA:
        assert m["source"][src+".py"]==srcs[src+".py"],src
    joint.resume(folder,marker,device)


def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        resume(folder,ck.reference(ck.locate(a.resume)),a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Instructions)
    if not a.origins:
        a.origins=ORIGINS[a.split]
    assert len(a.origins)==len(a.styles)
    pt=ck.reference(ck.locate(a.checkpoint))
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=pt,arm=a.arm,sources=ck.source(),
                   os_input=False,device=a.device,origins=a.origins,save=a.save,split=a.split,styles=a.styles,usd=0))
    for j,o in enumerate(a.origins):
        run(net,d,pt,folder,o,a.styles[j],a.arm,a.device,a.save and j==0,a.split)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--resume")
    p.add_argument("--name",required=True)
    p.add_argument("--origins",nargs="+",type=int)
    p.add_argument("--split",choices=tuple(ORIGINS),default="held")
    p.add_argument("--styles",nargs="+",type=int,default=STYLES)
    p.add_argument("--device",default="cuda")
    p.add_argument("--save",action="store_true")
    p.add_argument("--arm",choices=("base","exchanged","erased","sham","rotated","silent"),default="base")
    main(p.parse_args())
