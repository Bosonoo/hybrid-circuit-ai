"""V2JOIN. Each one of 128 streams learns a font and uses it through a visit.

The examiner never inserts a glyph into an answer, moves the pointer,
or steps the circuit for a second time. Action targets remain visible.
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
from joined import Joined
import linger
import paper_window as w
import read_reply as rr
import surface as ui
from visit_full import (fp,read,write,score,transform_random,RESUME,TOTAL)


ORIGINS=(8300021,8420021,8550021)
STYLES=(2,3,4)
START=384
DEPENDENCIES=("page","paper_window","rail_core","visit_full","core","sensor","contract",
              "echo_test","echo_world","joined","joint_visit","isolate_read","optical_links",
              "pulse","settle","shared_peak","rival_probe","linger","surface","histories",
              "read_reply","action_eval","focus","keystroke","shade","actuator","clocked")


def acceptance(task,events):
    # Check every actual down and every intervening tick. One stroke per
    # field. In particular an accidentally duplicated key is not a pass.
    a=e.Feedback(*events.unbind(-1))
    n=len(events)
    score=a.code.reshape(n,64,6).amax(2)
    hits=(score==task.copies)&(a.down.reshape(n,64,6).sum(-1)==1)
    wrong=(a.invalid|a.wrong|a.moved|a.misorder|a.held).bool().any(1)
    return (hits.all(1)&~wrong).cpu().numpy()


def aggregate(scores,turns,gestures,mask,lesson,drift,arm):
    n=len(mask)
    valid=np.array([[x["complete"] for x in r] for r in turns]+[
                    [x["ok"] for x in h] for h in gestures]).all(0)
    assert int(valid.sum())==scores["complete"]
    full=mask&valid
    for i in range(n):
        if not mask[i]:
            scores["first"][i]=[-1,"copy"]
    reoriented=turns[-1]
    replies=sum(r["typed"] for r in reoriented)
    clean=not any(lesson[k] for k in ("invalid","wrong","moved","misorder","held"))
    ok=bool(scores["passed"] and clean and int(full.sum())>=.90*n and drift==0.
            and (replies==n or arm not in ("exchanged","erased")))
    scores.update(dialogue_and_hand=scores["complete"],passed=ok,lesson=lesson,
                  complete=int(full.sum()),pairs=int((full[:n//2]&full[n//2:]).sum()),
                  calibration_ok=int(mask.sum()),prompt_correct=replies,drift=drift,
                  complete_mask=full.astype(int).tolist())
    return scores


def prepare(pad,style):
    echo_test.select(pad,style,pad.atlas.clone(),pad.glyphs.clone())


@torch.no_grad()
def run(net,d,checkpoint,folder,origin,style,arm="base",device="cuda",save=False):
    lesson=rr.conversation()
    n=len(lesson[0][0])
    rng=np.random.default_rng(origin+2079)
    order=np.stack([rng.permutation(8) for _ in range(n//2)])
    pad=w.Pad(device)
    task=e.make(pad,origin,style,"sham" if arm=="sham" else "learned")
    state,calibration=e.Bench(net,pad,task).run(task)
    stats=e.grade(task,state,calibration)
    mask=acceptance(task,calibration)
    assert stats["complete"]==int(mask.sum())
    ink=state.live.recent.clone()
    prepare(pad,style)
    loop=None
    action=None
    turns=[]
    gestures=[]
    for j,(inputs,expected) in enumerate(lesson):
        if j==2:
            for turn in range(8):
                task=histories.matched(origin+230003,order,turn,device)
                if action is None:
                    action=linger.Loop(net,task)
                before=ui.start(net,task,state)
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
                      ticks=START+2*TOTAL+8*128+RESUME,device=device,style=style,source=ck.source())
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
    scores=aggregate(score(turns,gestures),turns,gestures,mask,stats,drift,arm)
    ck.record(folder/f"visit_{origin}_{arm}.json",dict(origin=origin,arm=arm,seed=net.core.seed,
            style=style,ticks=START+3*TOTAL+8*128,summary=scores,turns=turns,gestures=gestures,order=order.tolist()))
    a=scores["hand"]
    lang=scores["language"]["turns"][-1]
    print(origin,style,arm,"complete",scores["complete"],"pairs",scores["pairs"],
          "final read/typed/complete",lang["seen"],lang["typed"],lang["complete"],
          "hand lost",scores["failed_hand"],"early/stuck/wrong",a["early"],a["stuck"],a["wrong"],
          "pass",scores["passed"],flush=True)


@torch.no_grad()
def resume(folder,marker,device):
    state=read(marker,device)
    m=state["meta"]
    assert not m["os_input"] and device==m["device"] and m["digest"]==fp(m["checkpoint"])
    net,d=assembly.load(m["checkpoint"],device)
    assert m["stamp"]==d["stamp"]
    srcs=ck.source()
    for src in DEPENDENCIES:
        assert m["source"][src+".py"]==srcs[src+".py"],src
    pad=w.Pad(device)
    prepare(pad,m["style"])
    screen=state["screen"]
    loop=w.Loop(net,pad,screen)
    random=transform_random(state["random"])
    ck.restore(random,device)
    after,observed=loop.run(screen,state["state"],TOTAL-RESUME)
    final=ck.rng(device)
    # Only open the answer tape after producing every remaining event.
    ref=read(ck.reference(ck.locate(marker).with_name("continuous.pt")),device)
    assert ref["marker"]==marker
    data=ref["tape"]
    discrete=[i for i,k in enumerate(w.FIELDS) if k not in ("alignment","peak")]
    gap=ck.differences(observed,data)
    out=dict(ticks=TOTAL-RESUME,histories=len(observed),first_ten=ck.differences(observed[:,:10],data[:,:10]),
             events_exact=torch.equal(observed[:,:,discrete],data[:,:,discrete]),tape_gap=gap,
             state_gap=ck.differences(after,ref["state"]),rng=ck.differences(final,transform_random(ref["random"])))
    out["passed"]=bool(out["events_exact"] and max(out["tape_gap"],out["state_gap"],out["rng"])<=1.e-6)
    ck.record(folder/"replay.json",out)
    print(out,flush=True)
    assert out["passed"]


def main(a):
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    if a.resume:
        resume(folder,ck.reference(ck.locate(a.resume)),a.device)
        return
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Joined)
    assert len(a.origins)==len(a.styles)
    pt=ck.reference(ck.locate(a.checkpoint))
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=pt,arm=a.arm,sources=ck.source(),
                   os_input=False,device=a.device,origins=a.origins,save=a.save,styles=a.styles,usd=0))
    for j,o in enumerate(a.origins):
        run(net,d,pt,folder,o,a.styles[j],a.arm,a.device,a.save and j==0)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint")
    g.add_argument("--resume")
    p.add_argument("--name",required=True)
    p.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    p.add_argument("--styles",nargs="+",type=int,default=STYLES)
    p.add_argument("--device",default="cuda")
    p.add_argument("--save",action="store_true")
    p.add_argument("--arm",choices=("base","exchanged","erased","sham"),default="base")
    main(p.parse_args())
