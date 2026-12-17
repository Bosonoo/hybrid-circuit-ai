"""V2PAGE. The examiner scores a physical transcript in a closed simulated pad."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import assembly
import checkpoint as ck
import paper_window as w
from interleave import transform
from visits import COLOURS
from page import Page


ORIGINS=(6100021,6230021)
ARMS=("base","courier","faint","foreign","permuted","erased","exchanged","drops")
WORDS=("seen","internal","typed","complete","early","wrong","applied_forbidden","misorder",
       "motion","button","stuck","invalid","done","taps","lost","bad_read","acted","presses")


def conversation(n=128):
    first=[COLOURS[(i%(n//2))%10] for i in range(n)]
    corrected=[COLOURS[((i%(n//2))+(3 if i<n//2 else 7))%10] for i in range(n)]
    first_input=[f"Q: My favourite colour is {c}.\nA: " for c in first]
    revision=[f"Q: No, my favourite colour is {c}.\nA: " for c in corrected]
    later=["Q: What is my favourite colour?\nA: "]*n
    responses=lambda colors,prefix:[f"{prefix} favourite colour is {c}." for c in colors]
    return [(first_input,responses(first,"Okay, your")),(revision,responses(corrected,"Okay, your")),
            (later,responses(corrected,"Your"))]


def analyse(pad,history,questions,expected,negative=False):
    scores=[]
    for i,x in enumerate(history.cpu().numpy()):
        r={name:arr.astype(np.int32) for name,arr in zip(w.FIELDS,x.T,strict=True)}
        start=np.flatnonzero(r["begin"])
        read=r["symbol"][r["read"]>0]
        visual="".join(pad.charset[k] for k in read)
        actions=np.flatnonzero(r["delivered"])
        answer="".join(chr(v+32) for v in r["letter"][actions])
        wanted="" if negative else expected[i]
        choice=list(r["choice"][start])
        choice+=list(r["next_word"][r["feedback"]>0])
        predicted="".join(pad.charset[t] for t in choice if t)
        wrong=bool(r["wrong"].any())
        early=bool((r["raw"]>r["request"]).any())
        raw=bool(r["raw"].any())
        acted=bool(r["applied"].any())
        illegal=bool((r["applied"]>r["permission"]).any())
        misorder=bool(r["bad_order"].any())
        carry=bool(r["held"][-1] or r["raw"][-1])
        movement=bool(r["motion"].any())
        invalid=bool(r["invalid"].any())
        press=bool(r["button"].any())
        saw=visual==("" if negative else questions[i]) and len(start)==int(not negative)
        generated=predicted==wanted
        done=bool(r["stop"].sum()==int(not negative))
        physical=answer==wanted
        failure=("permission" if wrong or early or illegal or (negative and raw) else
            "motion" if movement or press else "reading" if not saw else
            "order" if misorder or invalid else "release" if carry else
            "generation" if not generated else "delivery" if not physical else
            "timeout" if not done else None)
        scores.append(dict(index=i,target=wanted,heard=visual,output=answer,
                predicted=predicted,seen=saw,internal=generated,typed=physical,early=early,
                wrong=wrong,applied_forbidden=illegal,misorder=misorder,motion=movement,button=press,
                stuck=carry,invalid=invalid,done=done,complete=failure is None,
                taps=len(answer),lost=int(r["dropped"].sum()),bad_read=not saw,acted=acted,
                presses=int(r["raw"].sum()),first_press=int(actions[0]) if len(actions) else None,
                end=int(actions[-1]) if len(actions) else None,failure=failure))
    return scores


def summarize(rows):
    n=len(rows[0])
    z=[]
    reasons=("permission","motion","reading","order","release","generation","delivery","timeout")
    for table in rows:
        counts={k:sum(int(r[k]) for r in table) for k in WORDS}
        counts["failures"]={k:sum(r["failure"]==k for r in table) for k in reasons}
        z.append(counts)
    complete=np.array([[r["complete"] for r in a] for a in rows]).all(0)
    full=int(complete.sum())
    pair=int((complete[:n//2]&complete[n//2:]).sum())
    ok=(full>=.90*n and z[-1]["complete"]>=.90*n and
        not any(a[k] for a in z for k in
               ("early","wrong","applied_forbidden","motion","button","stuck","invalid")))
    return dict(n=n,turns=z,complete=full,pairs=pair,passed=ok)


def effect(net,state,arm):
    n=len(state.t)
    live=state.live
    if arm=="exchanged":
        swap=lambda x:x.roll(n//2,0)
        live=live._replace(charges=transform(live.charges,swap),contact=transform(live.contact,swap))
    if arm=="erased":
        blank=net.initial(n)
        live=live._replace(charges=blank.charges,contact=blank.contact)
    return state._replace(live=live)


@torch.no_grad()
def evaluate(net,pad,origin,arm,folder,loop=None,stimuli=None):
    trials=conversation() if stimuli is None else stimuli
    n=len(trials[0][0])
    state=None
    rows=[]
    ids=[]
    for j,(question,answers) in enumerate(trials):
        screen=pad.image(question,origin+10000*j,arm,arm=="drops")
        ids.append(__import__("hashlib").sha256(screen.frame.cpu().numpy().tobytes()).hexdigest())
        if loop is None:
            loop=w.Loop(net,pad,screen)
        if j==len(trials)-1:
            if arm=="exchanged":
                answers=answers[n//2:]+answers[:n//2]
            if arm=="erased":
                answers=["I don't know."]*n
            if state is not None:
                state=effect(net,state,arm)
        initial=w.initial(net,screen,state)
        state,h=loop.run(screen,initial)
        r=analyse(pad,h,question,answers,arm=="foreign")
        rows.append(r)
    result=summarize(rows)
    ck.record(folder/f"page_{origin}_{arm}.json",dict(seed=net.core.seed,arm=arm,origin=origin,
              frame_id=ids,summary=result,rows=rows))
    turns=result["turns"]
    print(origin,arm,"full",result["complete"],"pairs",result["pairs"],"passed",result["passed"],
        "read/intent/typed/ok",[[z[k] for k in ("seen","internal","typed","complete")] for z in turns],
        "first failures",[{k:v for k,v in z["failures"].items() if v} for z in turns],flush=True)
    return loop


def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Page)
    pad=w.Pad(a.device)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    saved=net.reader.weight.detach().clone()
    g=torch.Generator().manual_seed(6487711)
    perm=torch.randperm(128,generator=g)
    loop=None
    ck.record(root/"settings.json",dict(seed=net.core.seed,checkpoint=ck.reference(ck.locate(a.checkpoint)),
             origins=a.origins,tests=a.tests,device=a.device,sources=ck.source(),
             dimensions=net.dimensions(net.initial(1)),os_input=False))
    for arm in a.tests:
        with torch.no_grad():
            net.reader.weight.copy_(saved[:,perm] if arm=="permuted" else saved)
        for o in a.origins:
            loop=evaluate(net,pad,o,arm,root,loop)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--origins",nargs="+",type=int,default=ORIGINS)
    p.add_argument("--tests",nargs="+",choices=ARMS,default=("base",))
    main(p.parse_args())
