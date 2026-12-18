"""Does acknowledged key feedback teach the same circuit a new typeface?"""
import argparse
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
import assembly
import checkpoint as ck
import contract as io
import echo_world as echo
from fit_mature import parent_check
from pane_trial import Watch,examine,total
import pane_world
import paper_window as paper
from quiet_ink import QuietInk
import read_reply
import room_world
from runtime import copy
from trainer import now


TEACH=17012003
CHECK=17032013
DEV=(17052041,17072057)
ARMS=("learn","familiar","zoom","duplicate","foreign","erased","sham","stale","shuffled")
BATCH=8


class Studio(echo.Bench):
    """Render the feedback application into an independent physical world."""
    def __init__(self,net,pad,lesson,glass):
        self.glass=glass
        super().__init__(net,pad,lesson)

    def observe(self):
        # Reuse the ECHO fixture's drawing, including the cursor. The old
        # board is local to the application. The policy sees only its
        # enclosing desktop with the unaltered physical pointer feedback.
        st=self.state
        local=st._replace(body=st.body._replace(cursor=st.body.cursor-self.glass.place))
        self.state=local
        try:
            screen,allowed,wrote=super().observe()
        finally:
            self.state=st
        pixels=room_world.screen(screen.pixels,self.glass,st.body)
        return screen._replace(pixels=pixels,cursor=st.body.cursor),allowed,wrote

    def capture(self):
        # CUDA graph warmup must start with a physically valid cursor.
        self.state.body.cursor.add_(self.glass.place)
        super().capture()

    def step(self):
        obs,allowed,wrote=self.observe()
        st=self.state
        out,q,_=self.net.tick(obs,st.live)
        cmd=io.propose(out,st.body)
        b=st.body
        press=(cmd.keys[:,:io.K]>b.keys[:,:io.K])
        code=self.pad.layout[cmd.keys[:,io.K].long(),press.long().argmax(1)]
        other=(cmd.buttons.bool().any(1)|(cmd.wheel!=0.)|cmd.move)
        invalid=cmd.keys[:,io.K+1:].bool().any(1)|(press.any(1)&(code<0))
        real=io.veto(cmd,allowed&~invalid)
        # The only authorised actuator is the key field. Preserve all
        # physical levels that it actually accepts. Never centre a hand.
        next_body=b._replace(keys=real.keys,buttons=b.buttons*0.,displacement=b.displacement*0.)
        down=press.any(1)&allowed&~invalid
        wrong=cmd.keys.bool().any(1)&~allowed
        bad=down&((cmd.keys[:,io.K]!=b.keys[:,io.K])|b.keys[:,:io.K].bool().any(1))
        held=(st.clock%6==5)&(cmd.keys.bool().any(1)|cmd.buttons.bool().any(1))
        changed=(q.recent!=st.live.recent).flatten(1).any(1)
        record=echo.Feedback(down,torch.where(down,code,-1),invalid,wrong,other,bad,held,changed)
        next_state=echo.Hand(q,next_body,st.clock+1,wrote|down,down,torch.where(down,code,st.letter))
        copy(st,next_state)
        return torch.stack(record,-1)


def cards(net,device,origin,variant):
    pad=paper.Pad(device)
    salt=TEACH+origin-CHECK
    task=echo.make(pad,salt,2,variant,n=BATCH)
    glass,_=room_world.texture(BATCH,salt+2003,device)
    initial=echo.start(net,task)
    initial=initial._replace(body=initial.body._replace(cursor=initial.body.cursor+glass.place))
    bench=Studio(net,pad,task,glass)
    state,tape=bench.run(task,previous=initial)
    assert torch.equal(state.body.cursor,initial.body.cursor)
    stats=echo.grade(task,state,tape)
    stats["personal"]=int((archive(initial.live)!=archive(state.live)).flatten(1).any(1).sum())
    stats["links"]=int((initial.live.charges.links!=state.live.charges.links).flatten(1).any(1).sum())
    stats["all_up"]=bool(not state.body.keys.any() and not state.body.buttons.any())
    stats["passed"]=bool(stats["matched"]==stats["pressed"]==64*BATCH and
        stats["complete"]==BATCH and stats["assigned"]==(0 if variant in ("sham","stale") else 64*BATCH)
        and not stats["personal"] and not stats["links"] and stats["all_up"])
    data=dict(origin=origin,salt=salt,variant=variant,screen=proof(glass.wall),paper=proof(task.copies),
          entered=proof(state.live.recent),stats=stats,trace=tape.cpu().tolist())
    return state,data


def questions(net,device,start,origin,arm):
    style="bilinear" if arm=="zoom" else "nearest"
    size=160 if arm=="zoom" else 128
    mode=arm if arm in ("duplicate","foreign") else "single"
    name="bilinear125" if arm=="zoom" else mode
    pad=pane_world.Owner(device,style)
    if arm!="familiar":
        pad.atlas[:2].copy_(pad.atlas[2:3].expand_as(pad.atlas[:2]).clone())
        pad.glyphs[:2].copy_(pad.glyphs[2:3].expand_as(pad.glyphs[:2]).clone())
    state=io.detach(start,True)
    if arm=="erased":
        state.live.recent.zero_()
    recent=state.live.recent.clone()
    personal=archive(state.live).clone()
    loop=None
    rows=[]
    h=hashlib.sha256()
    for j,(text,answer) in enumerate(read_reply.conversation(BATCH)):
        salt=origin+j*1009
        paper_view=pad.image(text,salt,"foreign" if arm=="foreign" else "base")
        scene,target=pane_world.board(paper_view,salt,mode,size)
        h.update(scene.walls.cpu().numpy().tobytes())
        h.update(target.cpu().numpy().tobytes())
        h.update(scene.frame.cpu().numpy().tobytes())
        if loop is None:
            loop=Watch(net,pad,scene)
        other=paper.initial(net,scene,state)
        assert state.live is other.live and state.body is other.body
        state,trace=loop.follow(scene,other)
        n=len(paper.FIELDS)
        answers=read_reply.analyse(pad,trace[:,:,:n],text,answer,mode!="single")
        rows.append(examine(answers,trace[:,:,n:],target,size,name,scene))
    summary=total(rows,name)
    diff=(recent!=state.live.recent).flatten(1).any(1)
    long=(personal!=archive(state.live)).flatten(1).any(1)
    summary.update(recent_drift=int(diff.sum()),personal_drift=int(long.sum()))
    summary["qualified"]=bool(summary["passed"] and summary["complete"]==BATCH and
                        not summary["recent_drift"] and not summary["personal_drift"])
    return dict(origin=origin,arm=name,condition=arm,initial=proof(recent),digest=h.hexdigest(),
                entered=proof(state.live.recent),summary=summary,rows=rows)


@torch.no_grad()
def run(a):
    record=parent_check(a.checkpoint,"quietink.json")
    assert all(x["passed"] for x in record["checks"])
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is QuietInk
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    origins=(CHECK,) if a.split=="check" else tuple(o+j for o in DEV for j in range(0,32,BATCH))
    ck.record(out/"settings.json",dict(at=now(),checkpoint=a.checkpoint,stage=d["config"]["stage"],
              digest=record["sha256"],seed=net.core.seed,device=a.device,origins=origins,batch=BATCH,
              split=a.split,arms=a.arms,face=2,os_input=False,usd=0,sources=ck.source()))
    for origin in origins:
        calibrated=None
        for arm in a.arms:
            start=time.perf_counter()
            kind=arm if arm in ("stale","shuffled","sham") else "learn"
            if kind!="learn" or calibrated is None:
                state,data=cards(net,a.device,origin,kind)
                ck.record(out/f"feedback_{origin}_{kind}.json",data)
                print(origin,kind,"cards",data["stats"],flush=True)
                if kind=="learn":
                    calibrated=state
            else:
                state=calibrated
            observed=questions(net,a.device,state,origin,arm)
            observed["training"]=kind
            observed["seed"]=net.core.seed
            observed["seconds"]=time.perf_counter()-start
            ck.record(out/f"proofread_{origin}_{arm}.json",observed)
            q=observed["summary"]
            print(origin,arm,q["complete"],q["exact"],q["wrong"],q["link_ticks"],
                    q["recent_drift"],round(observed["seconds"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--split",choices=("check","dev"),default="check")
    p.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    run(p.parse_args())
