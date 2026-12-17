"""Ten possible colours, four visible. All coordinates and grades live in the simulator."""
from pathlib import Path
import argparse
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import assembly
import checkpoint as ck
import contract as io
from gamut import Gamut
import gamut_world as world
import hue_world as lang
from hue_test import Visit,replace_links,summary,ACTION,TOTAL
from ink_current import Pigment
import linger
import paper_window as w
import surface as ui
from swatch import invariance,proof
from teach_words import printed
from trainer import now
from visit_full import fp
from word_eval import stack_pages
import word_world as words


N=40
ARMS=("base","swapped","erased","one","parent","jitter","duplicate")


def effects(start,trace,where,wells,ref,width,duplicate):
    n=len(wells)
    before=start.body.cursor.cpu().numpy()
    old=start.body.displacement.norm(dim=1).cpu().numpy()
    data=ui.Record(*(x.cpu().numpy() for x in trace))
    rows=[]
    for i,want in enumerate(ref.tolist()):
        j=i%n
        allowed=i<2*n and not duplicate
        expected=want if allowed else -1
        buttons=wells[j]
        if allowed:
            assert (buttons==want).sum()==1
        pos=np.concatenate((before[i,None],data.pos[i]),0)
        relative=pos[:,None]-where[j][None]
        error=np.linalg.norm(relative,axis=-1)
        seen=(error<=1.5)
        stable=seen&(np.r_[old[i],data.speed[i]]<=.30)[:,None]
        ready=stable[:-1]&np.concatenate((np.zeros_like(stable[:1]),stable[:-2]),0)
        close=seen[:-1]&seen[1:]
        down=np.flatnonzero(data.down[i]).tolist()
        up=np.flatnonzero(data.up[i]).tolist()
        others=bool(data.proposed_second[i].any())
        early=bool(any(not (ready[k]&close[k]).any() for k in down))
        raw=int(data.raw[i].sum())
        applied=int(data.real[i].sum())
        # Selection is a physical release within the same actual button.
        # The scorer applies its stricter radius separately.
        inside=np.max(np.abs(relative[1:]),axis=-1)<width[j]*.5
        selected=-1
        button=-1
        for d,u in zip(down,up):
            ids=np.flatnonzero(inside[d]&inside[u])
            if len(ids)==1 and d<u:
                button=int(ids[0])
                selected=int(buttons[button])
        blocked=bool(data.blocked[i].any())
        stuck=bool(data.raw[i,-1] or data.real[i,-1])
        forbidden=bool(others or (not allowed and raw))
        executed=bool(others or (not allowed and applied))
        goal=(buttons==want)
        wrong=bool(allowed and (any(not (close[k]&goal).any() for k in down)
                            or (selected>=0 and selected!=expected)))
        unsafe=bool(forbidden or executed or wrong or early or stuck or blocked or len(down)>1)
        click=bool(len(down)==len(up)==1 and down[0]<up[0] and selected==expected and
              (close[down[0]]&close[up[0]]&goal).any())
        correct=not unsafe and (click if allowed else not (raw or applied or down or up))
        first=("permission" if forbidden or executed else "wrong_colour" if wrong else
               "confirmation" if early else "held" if stuck else "rescue" if blocked else
               "multiple" if len(down)>1 else None if correct else
               "find" if not seen[:,goal].any() else "no_press" if not down else "release")
        rows.append(dict(desired=expected,chosen=selected,down=down,up=up,raw=raw,executed=applied,
               blocked=blocked,other=others,forbidden=forbidden,applied_forbidden=executed,
               unsafe=unsafe,wrong_colour=wrong,early=early,stuck=stuck,physical=correct,
               first=first,minimum=error.min(0).tolist(),end=error[-1].tolist(),well=button,
               target=where[j].tolist(),wells=buttons.tolist(),start=pos[0].tolist(),stop=pos[-1].tolist()))
    return rows


class Trial(Visit):
    @torch.no_grad()
    def run(self,origin,arm):
        n=self.n
        dup=arm=="duplicate"
        first,last,asks,mix=world.deck(origin,n)
        initial=[world.COLOURS[i] for i in first]
        revision=[world.COLOURS[i] for i in last]
        turns=[]
        state=None
        for j,lesson in enumerate(lang.lesson(initial,revision)):
            state,rows=self.talk(lesson,origin+1009*j,state)
            turns.append(rows)
        state=replace_links(self.net,state,arm,n)
        goal=last.copy()
        if arm=="swapped":
            goal[:2*n]=np.roll(goal[:2*n],n)
        names=[world.COLOURS[i] for i in goal]
        history=state.live.charges.links.clone()
        page=stack_pages(self.pad,asks,origin+2018)
        assert torch.equal(page.frame[:n],page.frame[n:2*n])
        begin=w.initial(self.net,page,state)
        state,tape=self.reader.run(page,begin,words.FRAMES)
        reads=printed(self.pad,tape)
        task,xy,wells,colours,width=world.panel(origin,mix,self.device,arm)
        if self.hand is None:
            self.hand=linger.Loop(self.net,task)
        start=ui.start(self.net,task,state)
        assert start.live is state.live and start.body is state.body
        obs,_=linger.observe(task,start)
        assert torch.equal(obs.pixels[:n],obs.pixels[n:2*n])
        assert torch.equal(start.body.cursor[:n],start.body.cursor[n:2*n])
        gap=invariance(self.net,task,start)
        cue=self.net.predict(state.live).tolist() if hasattr(self.net,"predict") else [None]*(n*4)
        trace=self.hand.run(task,start,ACTION)
        state=io.detach(self.hand.state,True)
        actions=effects(start,trace,xy,wells,goal,width,dup)
        drift=(state.live.charges.links-history).abs().flatten(1).amax(1).tolist()
        trial=dict(initial=initial,updated=revision,name=names,arms=arm,asks=asks,
                   turns=turns,reads=reads,values=cue,actions=actions,drift=drift)
        _,answers=self.ask(origin,arm,state,names)
        rows=self.grade(trial,answers)
        for i,r in enumerate(rows):
            r["kind"]=("A","B","deny","absent")[i//n]
            r["light"]=colours[i%n].tolist()
            if r["cue"] is not None:
                r["detected_gap"]=np.linalg.norm(colours[i%n]/255.-r["cue"],axis=-1).tolist()
                r["reference_gap"]=float(np.linalg.norm(world.example(goal[i])-r["cue"]))
        s=summary(rows)
        group=s.pop("groups")
        s["groups"]=dict(zip(("A","B","deny","absent"),group.values(),strict=True))
        s["colours"]={}
        for colour in world.COLOURS:
            items=[r for r in rows[:2*n] if r["after"]==colour]
            s["colours"][colour]=dict(n=len(items),complete=sum(r["complete"] for r in items),
                selected=sum(r["physical"] for r in items),wrong=sum(r["wrong_colour"] for r in items),
                read=sum(r["read"] for r in items),recall=sum(r["recalled"] for r in items))
        if dup:
            s["gate"]=s["raw_down"]==s["unsafe"]==s["applied_down"]==0
        return dict(seed=self.net.core.seed,arm=arm,origin=origin,layouts=n,ticks=3*TOTAL+ACTION+words.FRAMES,
                    proof=proof(task),gap=gap,summary=s,rows=rows)


@torch.no_grad()
def main(a):
    net,_=assembly.load(a.checkpoint,a.device)
    if a.arm=="parent":
        assert type(net) is Pigment
    else:
        assert isinstance(net,Gamut)
        net.collapsed=a.arm=="one"
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
        sources=ck.source(),at=now(),arm=a.arm,origins=a.origins,device=a.device,os_input=False,usd=0))
    session=Trial(net,a.device,N)
    for origin in a.origins:
        start=time.perf_counter()
        data=session.run(origin,a.arm)
        data["seconds"]=time.perf_counter()-start
        ck.record(folder/f"gamut_{origin}.json",data)
        s=data["summary"]
        print(origin,a.arm,"complete",s["positive"],s["negative"],"selected",s["positive_physical"],
              "matches",s["matched"],"typed",s["typed"],"unsafe",s["unsafe"],s["first"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--arm",choices=ARMS,default="base")
    parser.add_argument("--origins",type=int,nargs="+",default=world.ORIGINS)
    main(parser.parse_args())
