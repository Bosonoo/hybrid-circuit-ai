"""One crop instead of three. This test supplies only generated observations."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
import dial
import dial_world
from fit_mature import parent_check
from mail_hand import BOTTOM
import mail_world
from one_view import VARIANTS
import room_world as room
import runtime
import tensor_clock as clock
from trainer import now
import wall_clock as wall


def same(first,second):
    n=0
    for i,(a,b) in enumerate(zip(runtime.tensors(first),runtime.tensors(second),strict=True)):
        if (a.dtype!=b.dtype or a.shape!=b.shape or
            a.detach().cpu().numpy().tobytes()!=b.detach().cpu().numpy().tobytes()):
            raise AssertionError(("unequal tensor",i,a.shape,b.shape))
        n+=1
    assert n
    return n


def models(stage,seed,device="cpu"):
    tag=f"v2{stage}{seed}/u001000.pt"
    meta=parent_check(tag,stage+".json")
    base,archive=assembly.load(tag,device)
    assert seed==meta["seed"]==base.core.seed and type(base) in VARIANTS
    ck.initialise(seed)
    variant=VARIANTS[type(base)](seed)
    variant.load_state_dict(archive["model"],strict=True)
    variant.core.refresh()
    variant.to(device).eval()
    for model in (base,variant):
        model.requires_grad_(False)
    assert base.state_dict().keys()==variant.state_dict().keys()
    same(tuple(base.state_dict().values()),tuple(variant.state_dict().values()))
    same(base.initial(1),variant.initial(1))
    assert base.dimensions(base.initial(1))==variant.dimensions(variant.initial(1))
    return base,variant,dict(checkpoint=tag,stage=stage,seed=seed,sha256=meta["sha256"])


def inputs(base):
    launch=clock.first(dial_world.make(93771,8,plain=True))
    back=clock.first(mail_world.deck(80111,8))
    for k in (0,2):
        deck=wall.deck(k)
        page=deck.surfaces[0]
        s=wall.pages.initial(base,page)._replace(body=io.rest(deck.start))
        original=deck.pad.observe(page,s)[0]
        def delayed(f):
            return f._replace(age=f.age+.04,fresh=torch.zeros_like(f.fresh))
        yield "cold_stale",delayed(original)
        yield "owner",original
        yield "repeat",delayed(original)
        yield "correction",deck.pad.observe(deck.surfaces[1],s)[0]
        mode=deck.surfaces[3]
        tiles=wall.two_ui.start(s)
        image=room.artwork(mode.board,tiles)
        image[:,:,dial.ROW:dial.ROW+dial.SIDE]=dial_world.paint(launch,launch.start)
        image[:,:,BOTTOM:]=dial_world.paint(back,back.start)
        for j in range(2):
            b=s.body._replace(cursor=mode.glass.place+torch.tensor([[11.75+3*j,110.5]]),
                 displacement=torch.tensor([[1.25,-.375]]))
            if j:
                b=b._replace(buttons=b.buttons.clone(),keys=b.keys.clone())
                b.buttons[0,0]=1.
                b.keys[0,dial.TAB]=1.
            frame=io.Observation(room.screen(image,mode.glass,b),b.cursor,b.displacement,b.buttons,b.keys,
                           original.elapsed,original.age,original.fresh)
            local=frame._replace(pixels=room.crop(frame.pixels,mode.glass),cursor=b.cursor-mode.glass.place)
            yield "both" if not j else "held",frame
            yield "both_small" if not j else "held_small",local
            yield "again",delayed(frame)
        yield "absent",original._replace(pixels=torch.full_like(original.pixels,.3))
        yield "native",room.observe(mode,tiles,True)
        yield "return",deck.pad.observe(deck.surfaces[-1],s)[0]


def advance(model,frame,state):
    with patch.object(model,"patch",wraps=model.patch) as lens:
        voltage,after,packet=model.tick(frame,state)
    proposal=io.propose(voltage,clock.body(frame))
    return (voltage,after,packet,proposal),lens.call_count


def trial(stage,seed):
    base,test,info=models(stage,seed)
    before=base.initial(1)
    current=test.initial(1)
    rows=[]
    for i,(kind,frame) in enumerate(inputs(base)):
        observed=wall.fingerprint(frame)
        x,a=advance(base,frame,before)
        y,b=advance(test,frame,current)
        count=same(x,y)
        assert observed==wall.fingerprint(frame)
        wide=frame.pixels.shape[-1]!=128
        assert (a,b)==((3,1) if wide else (0,0)),(kind,a,b)
        assert torch.isfinite(x[0].keys).all()
        before=x[1]
        current=y[1]
        rows.append(dict(i=i,kind=kind,wide=wide,first=a,shared=b,tensors=count,
                         active=bool(current.lens[0,5]>.5),input=observed,result=wall.fingerprint(x)))
    assert any(r["active"] and r["wide"] for r in rows)
    assert any(not r["active"] and r["wide"] for r in rows)
    return dict(**info,rows=rows,identical=True)


@torch.no_grad()
def run(name):
    torch.set_num_threads(1)
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(os_input=False,usd=0.,device="cpu",updates=0,at=now(),sources=ck.source()))
    all_results=[]
    for stage in ("roundtrip","folio"):
        for seed in (1,2,3):
            z=trial(stage,seed)
            tag=stage+str(seed)
            ck.record(folder/(tag+".json"),z)
            all_results.append(tag)
            print(stage,seed,len(z["rows"]),"ticks equal",flush=True)
    ck.record(folder/"one_view.json",dict(models=all_results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    run(parser.parse_args().name)
