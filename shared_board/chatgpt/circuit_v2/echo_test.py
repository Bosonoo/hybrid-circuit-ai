"""Train-free V2ECHO calibration, paired held typography and state replay."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

import assembly
import checkpoint as ck
import contract as io
from decouple import Sampled
import echo_world as e
from focus import savefit
from optical_links import Echo
import paper_window as w
import read_reply as rr
import visit_full as visit


def build(a):
    base,d=assembly.load(a.checkpoint,"cpu")
    assert type(base) is Sampled
    net=Echo(base.core.seed)
    net.load_state_dict(base.state_dict(),strict=True)
    net.core.refresh()
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    savefit(net,d,dest,a.checkpoint,"rehearse_echo",
            dict(learned=0,active="temporary optical associations from echoed keys"))


def select(pad,style,source,glyphs):
    pad.atlas[:2].copy_(source[style].expand_as(pad.atlas[:2]))
    pad.glyphs[:2].copy_(glyphs[style].expand_as(pad.glyphs[:2]))


@torch.no_grad()
def exam(net,pad,state,origin,style,arm,folder,loop=None):
    rows=[]
    tape=[]
    trials=rr.conversation(len(state.body.cursor))
    for j,(question,answers) in enumerate(trials):
        screen=pad.image(question,origin+10000*j,arm)
        if loop is None:
            loop=w.Loop(net,pad,screen)
        state,h=loop.run(screen,w.initial(net,screen,state))
        tape.append(h)
        rows.append(rr.analyse(pad,h,question,answers,arm=="foreign"))
    summary=rr.summarize(rows)
    tag=f"{arm}{style}"
    if folder is not None:
        ck.record(folder/f"page_{origin}_{tag}.json",dict(seed=net.core.seed,arm=tag,origin=origin,
                  summary=summary,rows=rows))
    return loop,state,torch.cat(tape,1),summary


def sheet(net,pad,task,previous=None):
    dummy=pad.image(["Q: Hello."]*len(task.style),8100021)
    return w.initial(net,dummy,previous)


@torch.no_grad()
def grade(a,net=None,cls=Echo):
    if net is None:
        net,_=assembly.load(a.checkpoint,a.device)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    assert isinstance(net,cls)
    pad=w.Pad(a.device)
    original=pad.atlas.clone()
    masks=pad.glyphs.clone()
    ck.record(folder/"settings.json",dict(seed=net.core.seed,device=a.device,sources=ck.source(),
         checkpoint=a.checkpoint,origins=a.origins,styles=a.styles,arms=a.arms,os_input=False,usd=0))
    lesson=None
    loop=None
    table=[]
    for arm in a.arms:
        for style in a.styles:
            for origin in a.origins:
                pad.atlas.copy_(original)
                pad.glyphs.copy_(masks)
                mode="shuffled" if arm=="corrected" else arm
                task=e.make(pad,origin,style,mode)
                if lesson is None:
                    lesson=e.Bench(net,pad,task)
                after,tape=lesson.run(task)
                taught=e.grade(task,after,tape)
                first=None
                if arm=="corrected":
                    first=taught
                    task=e.make(pad,origin+703,style,"learned")
                    after,tape=lesson.run(task,after)
                    taught=e.grade(task,after,tape)
                if arm=="delayed":
                    gap=e.make(pad,origin+1703,style,"sham")
                    after,gap_tape=lesson.run(gap,after,32)
                    first=e.grade(gap,after,gap_tape)
                if arm in ("erased","exchange"):
                    x=after.live.recent
                    z=torch.zeros_like(x) if arm=="erased" else x.reshape(-1,64,8).roll(7,1).reshape_as(x)
                    after=after._replace(live=after.live._replace(recent=z))
                before=sheet(net,pad,task,after)
                saved=before.live.recent.clone()
                if a.save and not table:
                    visit.write(folder,"after_keys",dict(state=before,checkpoint=a.checkpoint,
                        signature=visit.fp(a.checkpoint),device=a.device,sources=ck.source(),os_input=False,
                        style=style,origin=origin,arm=arm,random=ck.rng(a.device)))
                test_style=0 if arm=="old" else style
                select(pad,test_style,original,masks)
                loop,end,trace,report=exam(net,pad,before,origin,style,arm,folder,loop)
                delta=float((end.live.recent-saved).abs().amax())
                if a.save and not table:
                    visit.write(folder,"reference",dict(tape=trace,state=end,random=ck.rng(a.device)))
                row=dict(seed=net.core.seed,arm=arm,style=style,origin=origin,lesson=taught,
                   extra=first,drift=delta,complete=report["complete"],pairs=report["pairs"],
                   read=[x["seen"] for x in report["turns"]],passed=report["passed"])
                table.append(row)
                print(a.name,arm,style,origin,"taught",taught["complete"],"of",taught["n"],
                      "wrong",taught["wrong"],"stuck",taught["held"],"stored",taught["full"],
                      "complete",report["complete"],"read",row["read"],"drift",delta,flush=True)
                ck.log(folder/"echo.jsonl",row)
    ck.record(folder/"echo.json",table)


@torch.no_grad()
def resume(a):
    meta=visit.read(a.checkpoint,a.device)
    assert not meta["os_input"] and meta["device"]==a.device
    pt=meta["checkpoint"]
    assert visit.fp(pt)==meta["signature"]
    for key in ("echo_test","optical_links","page","rail_core","paper_window","shade","isolate_read","core"):
        assert meta["sources"][key+".py"]==ck.source()[key+".py"]
    net,_=assembly.load(pt,a.device)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    pad=w.Pad(a.device)
    style=meta["style"]
    select(pad,0 if meta["arm"]=="old" else style,pad.atlas.clone(),pad.glyphs.clone())
    ck.restore(visit.transform_random(meta["random"]),a.device)
    before=meta["state"]
    assert not before.body.keys.any() and not before.body.buttons.any()
    _,end,trace,result=exam(net,pad,before,meta["origin"],style,meta["arm"],root)
    final=ck.rng(a.device)
    other=ck.locate(a.checkpoint).with_name("reference.pt")
    ref=visit.read(ck.reference(other),a.device)
    out=dict(ticks=trace.shape[1],histories=len(trace),events_exact=torch.equal(trace,ref["tape"]),
             tape_gap=ck.differences(trace,ref["tape"]),state_gap=ck.differences(end,ref["state"]),
             rng=ck.differences(final,visit.transform_random(ref["random"])),correct=result["complete"])
    out["passed"]=out["events_exact"] and max(out["tape_gap"],out["state_gap"],out["rng"])==0
    ck.record(root/"replay.json",out)
    print(out,flush=True)
    assert out["passed"]


def cli():
    p=argparse.ArgumentParser()
    p.add_argument("verb",choices=("build","run","resume"))
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--styles",nargs="+",type=int,choices=range(6),default=(2,3,4,5,0,1))
    p.add_argument("--origins",nargs="+",type=int,default=(8010037,8090041))
    p.add_argument("--arms",nargs="+",choices=("learned","erased","sham","exchange","delayed","stale",
                   "shuffled","corrected","old","foreign"),default=["learned"])
    p.add_argument("--save",action="store_true")
    return p.parse_args()


if __name__=="__main__":
    args=cli()
    {"build":build,"run":grade,"resume":resume}[args.verb](args)
