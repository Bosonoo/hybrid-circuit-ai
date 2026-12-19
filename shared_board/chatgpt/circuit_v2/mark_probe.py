"""Does the body obscure the checker pattern used for locating marked windows?"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
from alias_run import proof
import atlas_test
import canvas_scene as desk
import checkpoint as ck
import contract as io
from fit_mature import parent_check
import mark_field as field
import page
import paper_window as pane
import pause_world
import room_world as room
from trainer import now
from vista import landing,sample_mark,tint


LABELS=("original","body","offset")
SETS=("clear","covered","missing","twin","foreign","inverted")


def measure(net,tiles,glass,positions,style,device,locate=field.locate):
    # Same host observation in every arm. No knowledge of the surface in the contacts.
    physical=io.rest(positions)
    light=room.screen(tiles,glass,physical).to(device)
    pointer=positions.to(device)
    mono=light.mean(1,keepdim=True)
    candidates=field.candidates(mono,net.marker)
    out=[]
    for k,cursor in enumerate((None,pointer,pointer+pointer.new_tensor([7.,0.]))):
        mark=locate(mono,candidates,cursor)
        if k==0:
            assert torch.equal(net.locate(mono),mark)
        view=landing(mark,tint(sample_mark(light,mark),net.tint))
        sample=net.patch(light,view)
        decided=page.header(sample)&(view[:,5]>.5)
        out.append((view.cpu(),decided.cpu()))
    # The two direct readings below are for scoring. They never feed the estimator.
    raw=room.crop(light.cpu(),glass)
    header=page.header(raw).tolist()
    region=raw.mean(1)[:,:16,16:32]
    kernel=net.marker.cpu().reshape(1,-1)
    unit=torch.ones((len(region),256))
    sample,_=field.normal(region.flatten(1),unit)
    direct=(sample*field.normal(kernel,unit)[0]).sum(1).abs().tolist()
    results=[]
    for i,r in enumerate(positions):
        z=dict(index=i,style=style,cursor=(r-glass.place[i]).tolist(),marker=direct[i],header=header[i])
        for name,(view,seen) in zip(LABELS,out,strict=True):
            found=bool(view[i,5]>.5)
            hit=bool((glass.place[i]==view[i,:2]).all() and view[i,2]==16.)
            z[name]=dict(found=found,place=hit,marked=bool(seen[i]),strength=float(view[i,3]),
                         rival=float(view[i,4]),size=int(view[i,2]))
        results.append(z)
    return results


def actual(net,pad,seed,device,locate=field.locate):
    index=7
    origin,_,_,layouts=atlas_test.setup(index)
    name=f"v2atlasgreet{seed}p07cut"
    saved=json.loads((ck.private(name)/f"cut_{origin}.json").read_bytes())
    assert all(row["idle"]["moved"]==0 and row["idle"]["raw"]==0 for row in saved["replies"])
    # CUDA uses a reciprocal for the uint8-to-light conversion. Reproduce the
    # original rounding of antialiased glyphs even though the walls stay on CPU.
    setting=json.loads((ck.private(name)/"settings.json").read_bytes())
    assert setting["layouts"]==layouts and setting["origin"]==origin
    renderer=pane.Pad(setting["device"])
    screen,words=pause_world.resolutions(renderer,layouts,origin)
    screen=pane.Screen(*(t.cpu() for t in screen))
    assert saved["choices"]==proof(screen.frame)
    display=desk.Desktop(origin,8,"cpu")
    assert display.address==saved["placement"]
    x=display.letter
    position=display.art.place+torch.tensor([r["endpoint"] for r in saved["replies"]])
    out=[]
    for j in range(4):
        s=pane.Screen(*(p[j*8:(j+1)*8] for p in screen))
        light=s.frame[:,None].expand(-1,3,-1,-1)
        for key,xy in (("endpoint",position),("away",x.place+torch.tensor([66.,70.]))):
            out.extend(dict(slot=j,**row) for row in measure(net,light,x,xy,key,device,locate))
    return out


def fresh(net,pad,seed,device,locate=field.locate,origins=(23910583,23960597)):
    for dim in (False,True):
        origin=origins[int(dim)]+5003*seed
        phrases=["Keep the old colour.","Use that colour.","Make the change.","Wait for now."]
        prompts=[phrases[i%4] for i in range(128)]
        view=pad.image(prompts,origin,arm="faint" if dim else "base")
        generator=torch.Generator().manual_seed(origin+571)
        offset=torch.randint(0,16,(128,2),generator=generator)+torch.tensor([16,0])
        for start in range(0,128,8):
            # Disjoint per-batch seeds. Reuse the background and hand across arms.
            glass,_=room.texture(8,origin+start,"cpu","missing")
            part=slice(start,start+8)
            position=glass.place+offset[part]
            for style in SETS:
                lit=view.frame[part].clone()
                location=glass
                cursor=position
                if style=="clear":
                    cursor=glass.place+torch.tensor([66.,70.])
                elif style=="missing":
                    lit[:,:16,16:32]=view.background[part,None,None]
                elif style=="twin":
                    shift=torch.where(glass.place[:,:1]<640,215,-215)
                    location=glass._replace(other=glass.address+shift)
                elif style=="foreign":
                    lit[:,:8,:8]=view.background[part,None,None]+view.gain[part,None,None]*pad.cross
                elif style=="inverted":
                    lit=1.-lit
                field=lit[:,None].expand(-1,3,-1,-1)
                for r in measure(net,field,location,cursor,style,device,locate):
                    yield dict(origin=origin,dim=dim,id=start+r["index"],**r)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,a.device)
    reference=parent_check(a.checkpoint,"greet.json")
    seed=net.core.seed
    assert reference["seed"]==seed and reference["verified"]
    meta=dict(seed=seed,checkpoint=a.checkpoint,sha256=reference["sha256"],labels=LABELS,device=a.device,
         threshold=.96,os_input=False,updates=0,usd=0.)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    start=time.perf_counter()
    pad=pane.Pad("cpu")
    assert torch.all(pad.atlas[:,0]==0)
    original=actual(net,pad,seed,a.device)
    ck.record(folder/"actual.json",original)
    print(seed,original[2],flush=True)
    rows=list(fresh(net,pad,seed,a.device))
    duration=time.perf_counter()-start
    ck.record(folder/"mark.json",dict(**meta,rows=rows,seconds=duration))
    print(seed,len(rows),round(duration,1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(p.parse_args())
