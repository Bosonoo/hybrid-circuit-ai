"""End-to-end timings with a CPU simulator, full RGB upload and device readback.

This is not a graphics or conversation score. The complete grading for
the same scenes is in room_test. Never opens a physical input device.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import contract as io
import device_clock
from fit_mature import parent_check
import hue_world
import pane_world
import paper_window as pages
import room_world as room
from runtime import tensors
from tensor_clock import Check,first
from timing import distribution
from trainer import now
import two_school as school
from two_test import STEPS
import two_ui
from visit_full import TOTAL
import word_world as words


LENGTH=STEPS+3*TOTAL+words.FRAMES


def letters(pad,screen,s,frame,allowed,nxt,cmd):
    """CPU side of paper_window.advance, without any optical or language head."""
    levels=cmd.keys
    press=levels[:,:io.K]>s.body.keys[:,:io.K]
    finger=press.long().argmax(1)
    code=pad.layout[levels[:,io.K].long(),finger]
    bad=levels[:,io.K+1:].bool().any(1)|(press.any(1)&(code<0))
    allowed_now=allowed&~bad
    down=press.any(1)&allowed_now
    missed=down&(screen.drop==s.position)&~s.missed
    delivered=down&~missed
    actual=levels*allowed_now[:,None]
    actual[:,:io.K]*=~missed[:,None]
    # Any emitted key has an effect, including an incorrect one.
    index=s.position.clamp_max(47)[:,None]
    char=torch.where((delivered&(s.position<48))[:,None],code[:,None],s.echo.gather(1,index))
    text=s.echo.scatter(1,index,char)
    body=s.body._replace(keys=actual,displacement=s.body.displacement*0.,buttons=s.body.buttons*0.)
    after=pages.Session(nxt,body,text,s.position+delivered.long(),s.t+1,frame,s.missed|missed)
    return after


def graphics(board,s,nxt,cmd):
    b,_,blocked=room.move(s.body,cmd,board.glass)
    old=room.relative(s,board.glass)
    local=b._replace(cursor=b.cursor-board.glass.place)
    state,_,_=room.transact(board.board,old,nxt,local)
    return state._replace(body=b),blocked


def deck(index):
    """First held matched ROOM layout. No scene metadata reaches Replay."""
    assert index in (0,2)
    salt=school.CHECK
    n=8
    note=school.panel(salt,n)
    group=slice(index*n,index*n+n)
    sheet=school.world(salt,note,"base","cpu")
    glass,start=room.texture(n,room.ROOM_SEED+salt,"cpu")
    board=two_ui.Board(*(x[group][:1] for x in sheet))
    mode=room.RoomBoard(board,first(glass))
    old=[school.PIGMENTS[i] for i in note["old"]]
    fav=[school.PIGMENTS[i] for i in note["fav"]]
    messages=hue_world.lesson(old,fav)+[(note["requests"],[""]*(4*n)),None,hue_world.recall(fav)]
    pad=pane_world.Owner("cpu")
    surfaces=[]
    answers=[]
    for j,offset in enumerate((2003,3012,6043,0,8069)):
        if j==3:
            surfaces.append(mode)
            continue
        sid=salt+offset
        text,response=messages[j]
        page=(words.sheet(pad,text[group],sid) if j==2 else pad.image(text[group],sid))
        screen,_=pane_world.board(page,room.ROOM_SEED+sid,"single")
        surfaces.append(first(screen))
        answers.append(response[group][0])
    return SimpleNamespace(surfaces=surfaces,pad=pad,start=start[:1],answers=answers)


def displayed(session):
    return "".join(chr(32+k) for k in session.echo[0,:int(session.position[0])].tolist())


def fingerprint(stream):
    h=hashlib.sha256()
    for t in tensors(stream):
        x=t.detach().contiguous().cpu().numpy()
        h.update(x.dtype.str.encode())
        h.update(x.tobytes())
    return h.hexdigest()


def summary(latency):
    return {name:distribution(values) for name,values in zip(
        ("render","host","apply","including_render"),zip(*latency,strict=True),strict=True)}


class Trace:
    """The timed route sees a CPU command. The later audit also receives the state."""
    def __init__(self,program,net,compare):
        self.program=program
        self.reference=device_clock.Eager(net)
        self.exam=Check(self.reference,program.inspect) if compare else None
        self.state=self.reference.initial(1)
        self.other=io.detach(self.state,True)
        self.latency=[]
        self.actions=[]
        self.counts=Counter()

    def step(self,frame):
        if self.exam:
            self.state,self.other,c=self.exam.compare(frame,self.state,self.other)
        else:
            c,_,self.state=self.program(frame,self.state)
        return c

    def add(self,times,c,wrong):
        a,b,d,e=times
        self.latency.append((1000*(b-a),1000*(d-b),1000*(e-d),1000*(e-a)))
        self.actions.append(c)
        self.counts["blocked"]+=int(wrong.any())
        self.counts["move"]+=int(c.move.any())
        self.counts["key"]+=int(c.keys.any())
        self.counts["button"]+=int(c.buttons.any())
        self.counts["wheel"]+=int(c.wheel.any())


def execute(source,run,limit=LENGTH):
    s=None
    answers=[]
    drawing=None
    markers={}
    for j,(screen,ticks) in enumerate(zip(source.surfaces,(TOTAL,TOTAL,words.FRAMES,STEPS,TOTAL),strict=True)):
        if len(run.actions)==limit:
            break
        if j==3:
            s=two_ui.start(s)
        elif j==0:
            s=pages.initial(run.reference,screen)._replace(body=io.rest(source.start),live=run.state)
        else:
            s=pages.initial(run.reference,screen,s)
        first_tick=len(run.actions)
        for _ in range(min(ticks,limit-first_tick)):
            start=perf_counter()
            if j==3:
                frame=room.observe(screen,s)
            else:
                frame,echo,allowed=source.pad.observe(screen,s)
            sampled=perf_counter()
            cmd=run.step(frame)
            done=perf_counter()
            if j==3:
                s,denied=graphics(screen,s,run.state,cmd)
            else:
                s=letters(source.pad,screen,s,echo,allowed,run.state,cmd)
                denied=(cmd.keys!=s.body.keys).any(1)|cmd.buttons.bool().any(1)|(cmd.wheel!=0)|cmd.move
            end=perf_counter()
            run.add((start,sampled,done,end),cmd,denied)
        markers[j]=(first_tick,len(run.actions))
        if j==3:
            drawing=dict(ink=int(s.canvas.sum()),raster=fingerprint(s.raster),
                         primary=s.colour.tolist(),secondary=s.second.tolist())
        else:
            answers.append(displayed(s))
    tape=io.Command(*(torch.cat(q,0) for q in zip(*run.actions,strict=True)))
    if not all(torch.isfinite(v).all() for v in tape):
        raise ArithmeticError("nonfinite device")
    terminal=run.other if run.exam else run.state
    info=dict(ticks=len(run.actions),tape=fingerprint(tape),state=fingerprint(terminal),
              applied=fingerprint(s.body),events=dict(run.counts),drawing=drawing,
              echoed=answers,correct=answers==source.answers)
    if run.exam:
        info["equivalence"]=run.exam.score()
    return info,markers


def setup(name,stem,i,fixture,load,family="quietink"):
    assert family in ("quietink","roundtrip")
    leaf="u000600.pt" if family=="quietink" else "u001000.pt"
    checkpoint=f"{stem}{i}/{leaf}"
    proof=parent_check(checkpoint,family+".json")
    net,d=assembly.load(checkpoint,"cuda")
    assert net.core.seed==i
    if family=="quietink":
        assert all(x["passed"] for x in proof["checks"])
    else:
        assert d["config"]["stage"]=="rehearse_roundtrip" and proof["neutral"]==0.
    net.requires_grad_(False).eval()
    net.core.refresh()
    folder=ck.private(name+str(i))
    folder.mkdir(exist_ok=False)
    n=64 if fixture else LENGTH
    ck.record(folder/"settings.json",dict(checkpoint=checkpoint,digest=proof["sha256"],
           seed=i,device="cuda",setup="wall",full=not fixture,cases=[0,2],ticks=n,
           origin=school.CHECK,source=ck.source(),at=now(),load=load,os_input=False,usd=0))
    samples=[deck(k) for k in (0,2)]
    warm=samples[0]
    s=pages.initial(device_clock.Eager(net),warm.surfaces[0])._replace(body=io.rest(warm.start))
    frame=warm.pad.observe(warm.surfaces[0],s)[0]
    assert frame.pixels.shape==(1,3,720,1280)
    replay=device_clock.Replay(net,frame)
    ck.record(folder/"wall_setup.json",replay.meta)
    st=s.live
    for _ in range(64):
        _,_,st=replay(frame,st)
    timed=[]
    figures={"all":[],"pages":[],"graphic":[]}
    for sample in samples:
        item=Trace(replay,net,False)
        result,markers=execute(sample,item,n)
        timed.append(result)
        figures["all"].extend(item.latency)
        for j,(a,b) in markers.items():
            figures["graphic" if j==3 else "pages"].extend(item.latency[a:b])
    stats={key:summary(m) for key,m in figures.items() if m}
    ck.record(folder/"wall_timing.json",dict(timed=timed,latency=stats))
    print(i,"timed",stats["all"],[r["events"] for r in timed],flush=True)
    return folder,net,replay,samples,n,timed


def validate(folder,net,replay,samples,n,timed,reference=None):
    records=[]
    for sample,stored in zip(samples,timed,strict=True):
        other=Trace(replay,net,True)
        if reference is not None:
            other.reference,inspect=reference(net,replay)
            other.exam=Check(other.reference,inspect)
        again,_=execute(sample,other,n)
        test=again.pop("equivalence")
        equal=again==stored
        records.append(dict(eager=test,repeated=equal,reference=again))
        print(net.core.seed,equal,test,flush=True)
    ck.record(folder/"wall_comparison.json",records)
    return all(q["repeated"] and q["eager"]["passed"] for q in records)


@torch.no_grad()
def run(opt):
    if not opt.fixture and opt.seeds!=[1,2,3]:
        raise ValueError("Run all measured seeds")
    tests=[setup(opt.name,opt.stem,i,opt.fixture,opt.load) for i in opt.seeds]
    print("Finished timing. Verifying each graph.",flush=True)
    passed=[validate(*r) for r in tests]
    if not all(passed):
        raise ArithmeticError("graph differs from reference")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--stem",default="v2quietink")
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=[1,2,3])
    p.add_argument("--load",choices=("shared","isolated"),default="shared")
    run(p.parse_args())
