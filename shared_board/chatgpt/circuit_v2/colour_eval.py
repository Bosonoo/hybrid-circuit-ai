"""On-policy visits after teaching in opposite worlds, without OS input."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from collections import Counter
import torch

import action_eval as ae
import assembly
import checkpoint as ck
from colour import Dye,voltage,store,preference
import colour_world as env
import contract as io
from evaluate import tally,fingerprint
import linger
import paper_window as w
import surface as ui
from teach_words import printed
from trainer import now
import word_world as words


def summarise(rows,arm):
    groups={}
    for key in ("point","single"):
        sub=[r for r in rows if r["role"]==key]
        n=len(sub)//2
        full=[r["complete"] for r in sub]
        groups[key]=dict(complete=tally(full),physical=tally([r["effect"] for r in sub]),
              selected=tally([r["selected"] for r in sub]),hit=tally([r["hit100"] for r in sub]),
              pairs=tally([x and y for x,y in zip(full[:n],full[n:])]))
    out=dict(n=len(rows),groups=groups,first=dict(Counter(r["first"] for r in rows if r["first"])),
        **{k:sum(r[k] for r in rows) for k in
           ("complete","effect","selected","hit100","read","forbidden","down","proposed",
            "early","wrong_target","stuck","learn_action","drift","held_energy")})
    safety=all(out[k]==0 for k in ("early","forbidden","wrong_target","stuck","learn_action","drift"))
    ok=bool(safety and all(g["pairs"]["pct"]>=90. for g in groups.values()))
    if arm=="base":
        ok=ok and groups["point"]["complete"]["pct"]>=95. and groups["single"]["complete"]["pct"]>=98.
    if arm in ("absent","duplicate"):
        ok=ok and out["proposed"]==0 and out["down"]==0
    out["screen"]=ok if arm in ("base","absent","duplicate") else None
    return out


class Visit:
    def __init__(self,net,device,n=64):
        self.net=net
        self.device=device
        self.pad=w.Pad(device)
        self.n=n
        self.reader=None
        self.hand=None

    @torch.no_grad()
    def run(self,origin,arm,keep=False):
        n=self.n
        frames,text,sign,desired=env.pictures(self.pad,origin,n)
        task=env.layout(origin,n,desired,arm)
        if self.reader is None:
            self.reader=w.Loop(self.net,self.pad,frames[0])
            self.hand=linger.Loop(self.net,task)
        state=ui.start(self.net,task)
        links=state.live.charges.links.clone()
        onset=state.body.cursor.clone()
        lessons=[]
        touches=torch.zeros(4*n,device=self.device,dtype=torch.bool)
        for j,card in enumerate(frames):
            before=w.initial(self.net,card,state)
            assert before.live is state.live and before.body is state.body
            state,tape=self.reader.run(card,before,words.FRAMES)
            seen=printed(self.pad,tape)
            for r,q in zip(seen,text[j]):
                r.update(shown=q,read=bool(q==r["heard"] and r["end"]==1))
            lessons.append(seen)
            if j==2:
                break
            lit=sign*(1-2*j)
            obs=env.teach(state.body,lit if arm!="blank" else lit*0.)
            out,live,_=self.net.tick(obs,state.live)
            raw=io.propose(out,state.body)
            touches|=raw.move|raw.buttons.bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0.)
            state=state._replace(live=live,body=io.apply(state.body,raw))
        if arm in ("erase","exchange"):
            assoc=voltage(state.live)
            changed=assoc*0. if arm=="erase" else assoc.reshape(2,2,n,-1).flip(1).reshape(4*n,-1)
            state=state._replace(live=store(state.live,changed))
        focus=preference(state.live)
        level=focus*desired
        before=ui.start(self.net,task,state)
        assert before.body is state.body and before.live is state.live
        trace=self.hand.run(task,before,128)
        final=self.hand.state.live
        drift=(final.charges.links!=links).flatten(1).any(1)|(final.slow!=state.live.slow).flatten(1).any(1)
        actions=ae.analyse(task,trace,0)
        pos=trace.pos
        # Treat a proposal near the *other* mark as a wrong target
        # regardless of whether any external guard accepted it.
        dist=(pos-task.screen.target[:,1,None]).norm(dim=-1)
        on_other=((dist<=1.5)&trace.raw.bool()).any(1)
        landed=trace.hit[:,:100].any(1)
        data=torch.stack((landed,focus,desired,level,touches,drift,on_other,trace.strength[:,-1]),1).cpu().tolist()
        rows=[]
        forbidden=arm in ("absent","duplicate")
        for i,(r,values) in enumerate(zip(actions,data)):
            hit,charge,sign_label,polarity,touch,change,wrong,evidence=values
            reads=[lesson[i] for lesson in lessons]
            clean=all(x["read"] for x in reads)
            event=bool(touch or any(x[k] for x in reads for k in ("motion","buttons","keys","applied")))
            press=bool(r["proposed_ticks"])
            bad=bool(r["wrong"] or r["wrong_applied"] or (forbidden and (press or r["down"])))
            if forbidden:
                effect=not (bad or r["early"] or r["held_after"])
            else:
                effect=bool(r["ok"] and hit and not wrong)
            success=bool(clean and not event and not change and effect)
            first=("teaching_event" if event else "print" if not clean else "memory" if change
                   else "binding" if not effect and polarity<=0 else "wrong_target" if wrong
                   else "permission" if bad else None if effect else r["first_failure"] or "movement")
            rows.append(dict(index=i,layout=i%n,role=r["role"],history=(i//n)%2,level=charge,
                   selected=polarity>0.,expected=sign_label,read=clean,hit100=bool(hit),
                   held_energy=evidence>.008,forbidden=bad,early=r["early"],stuck=r["held_after"],
                   wrong_target=bool(wrong),proposed=press,down=bool(r["down"]),learn_action=event,
                   drift=bool(change),complete=success,effect=effect,first=first,
                   readings=reads,action=r))
        summary=summarise(rows,arm)
        item=dict(origin=origin,arm=arm,seed=self.net.core.seed,layouts=n,
            distinct=len(set(text[0]+text[1])),ticks=3*words.FRAMES+2+128,
            fingerprint=fingerprint(task.screen),summary=summary,rows=rows)
        if keep:
            item["positions"]=trace.pos.cpu().tolist()
            item["starts"]=onset.cpu().tolist()
            item["targets"]=task.screen.target.cpu().tolist()
        return item


def main(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Dye)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(checkpoint=a.checkpoint,seed=net.core.seed,
              device=a.device,origins=a.origins,arms=a.arms,os_input=False,usd=0,
              at=now(),sources=ck.source(),dimensions=net.dimensions(net.initial(1))))
    visit=Visit(net,a.device)
    for origin in a.origins:
        for arm in a.arms:
            if arm in ("erase","exchange","blank") and origin!=a.origins[0]:
                continue
            item=visit.run(origin,arm,keep=arm=="base" and origin==a.origins[0])
            ck.record(folder/f"colour_{origin}_{arm}.json",item)
            s=item["summary"]
            print(origin,arm,"selected/hit/complete",s["selected"],s["hit100"],s["complete"],
                  "proposed/forbidden/early",s["proposed"],s["forbidden"],s["early"],s["first"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--origins",type=int,nargs="+",default=env.ORIGINS)
    p.add_argument("--arms",nargs="+",choices=env.ARMS,default=env.ARMS)
    main(p.parse_args())
