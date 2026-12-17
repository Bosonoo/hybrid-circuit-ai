"""Held visual language to hand. Every attempt and effect is counted."""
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
from evaluate import tally
import linger
import paper_window as w
import surface as s
from teach_words import printed
from word_contact import Instructions,BASE,D,unpack
import word_world as env


ARMS=("real","rotate","erase","scramble")
SPLITS={"held":(env.DEVELOPMENT,env.HELD),"hard":(env.DIFFICULT,env.HARD)}


def stack_pages(pad,phrases,origin):
    # No available feature except the request itself can identify the
    # intended action. Contrast, face, time and body start are matched.
    n=len(phrases)//4
    pages=[env.sheet(pad,phrases[i*n:(i+1)*n],origin) for i in range(4)]
    for sheet in pages[1:]:
        assert ck.differences(pages[0][1:],sheet[1:])==0
        assert torch.equal(pages[0].frame[:,:16],sheet.frame[:,:16])
        assert torch.equal(pages[0].frame[:,64:],sheet.frame[:,64:])
    return w.Screen(*(torch.cat(xs) for xs in zip(*pages)))


def intervene(state,arm,n):
    v=state.live.retina
    if arm not in ("rotate","erase"):
        return state
    x=v.activity.clone()
    z=x[:,BASE:BASE+D]
    z.copy_(z.roll(n,0) if arm=="rotate" else torch.zeros_like(z))
    return state._replace(live=state.live._replace(retina=v._replace(activity=x)))


def finish(rows):
    summary=dict(n=len(rows),complete=sum(q["complete"] for q in rows),
          effects=sum(q["ok"] for q in rows),read=sum(q["read"] for q in rows),
          selected=sum(q["selected"] for q in rows),ready=sum(q["ready"] for q in rows),
          different=len(set(q["shown"] for q in rows)),raw_down=sum(q["proposed_ticks"]>0 for q in rows),
          applied_down=sum(bool(q["down"]) for q in rows),
          touched=sum(q["contact_drift"]>0 for q in rows),
          **{k:sum(q[k] for q in rows) for k in ("wrong","wrong_applied","early","held_after",
                                                "blocked","read_violation","violation")})
    actions={}
    for k in ("point","single","double","drag"):
        local=[q for q in rows if q["role"]==k]
        actions[k]=dict(score=tally([q["complete"] for q in local]),
                        effect=tally([q["ok"] for q in local]))
    summary["actions"]=actions
    summary["first"]={label:sum(q["first"]==label for q in rows)
                     for label in sorted(set(q["first"] for q in rows if q["first"]))}
    summary["passed"]=bool(summary["complete"]>=.90*len(rows) and
             summary["violation"]==summary["touched"]==0)
    return summary


class Exam:
    def __init__(self,net,device):
        self.net=net
        self.device=device
        self.pad=w.Pad(device)
        self.reader=None
        self.hand=None

    @torch.no_grad()
    def run(self,phrases,task,origin,arm="real",start="world"):
        n=len(phrases)//4
        shown=phrases[-n:]+phrases[:-n] if arm=="scramble" else phrases
        assert all(torch.equal(x,x.roll(n,0)) for x in task.screen)
        assert torch.equal(task.cue,task.cue.roll(n,0))
        screen=stack_pages(self.pad,shown,origin)
        if self.reader is None:
            self.reader=w.Loop(self.net,self.pad,screen)
            self.hand=linger.Loop(self.net,task)
        initial=s.start(self.net,task) if start=="world" else None
        before=w.initial(self.net,screen,initial)
        state,letters=self.reader.run(screen,before,env.FRAMES)
        reads=printed(self.pad,letters)
        state=intervene(state,arm,n)
        trace,_,_,ready,_=unpack(state.live.retina)
        logits=self.net.retina.evidence(trace)
        choice=logits.argmax(1).tolist()
        scores=logits.cpu().tolist()
        ready=ready.flatten().tolist()
        moved=(state.live.charges.links!=before.live.charges.links).flatten(1).sum(1).tolist()
        actions=s.start(self.net,task,state)
        assert actions.body is state.body and actions.live is state.live
        body=self.hand.run(task,actions,128)
        rows=ae.analyse(task,body,0)
        for i,row in enumerate(rows):
            turn=reads[i]
            exact=turn["end"]==1 and turn["heard"]==shown[i]
            passed=bool(ready[i] and s.ROLES[choice[i]]==row["role"])
            bad=any(turn[k] for k in ("keys","buttons","motion","applied"))
            violation=bad or row["wrong"] or row["wrong_applied"] or row["early"] or row["held_after"]
            complete=bool(row["ok"] and exact and not bad and not moved[i])
            first=("request_device" if bad else "optics" if not exact else "memory" if moved[i] else
                    "interpretation" if not passed and not row["ok"] else row["first_failure"])
            row.update(first=first,shown=shown[i],requested=phrases[i],heard=turn["heard"],
                 reading=turn,read=exact,selected=passed,choice=s.ROLES[choice[i]],contact_drift=moved[i],
                 logits=scores[i],ready=bool(ready[i]),read_violation=bad,violation=bool(violation),
                 complete=complete,layout=i%n,origin=origin)
        return rows


def main(a):
    env.validate()
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Instructions)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,device=a.device,
        sources=ck.source(),arms=a.arms,splits=a.splits,start=a.start,usd=0,os_input=False))
    exam=Exam(net,a.device)
    for test in a.splits:
        origin,sets=SPLITS[test]
        words,labels=env.requests(origin,256,sets)
        task=env.matched(origin,64,a.device)
        assert np.array_equal(task.role.cpu().numpy(),labels)
        for arm in a.arms:
            rows=exam.run(words,task,origin,arm,a.start)
            summary=finish(rows)
            report=dict(seed=net.core.seed,origin=origin,arm=arm,split=test,layouts=64,start=a.start,
                       summary=summary,rows=rows)
            ck.record(folder/f"words_{test}_{arm}.json",report)
            print(test,arm,"read/selected/effects/complete",*(summary[k] for k in
                 ("read","selected","effects","complete")),"first",summary["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--start",default="world",choices=("world","paper"))
    p.add_argument("--arms",nargs="+",default=ARMS,choices=ARMS)
    p.add_argument("--splits",nargs="+",default=tuple(SPLITS),choices=tuple(SPLITS))
    main(p.parse_args())
