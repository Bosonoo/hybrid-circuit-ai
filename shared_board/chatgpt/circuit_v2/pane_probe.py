"""Held-out measurement of the aperture. No dialogue credit here."""
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from pane_field import Frame,WIDTH,HEIGHT,NATIVE
from pane_world import Owner,board
import paper_window as w
from read_reply import conversation
from trainer import now


ORIGIN=16331801
GROUPS=(("single",128,128,"nearest"),("duplicate",64,128,"nearest"),
        ("missing",64,128,"nearest"),("clipped",64,128,"nearest"),
        ("single",64,160,"nearest"),("single",64,192,"nearest"),
        ("single",64,160,"bilinear"),("single",64,192,"bilinear"))


def exercise(net,pad,scene,state,obs,local,lens):
    # Changing only the examiner's private device permission and future
    # fault schedule must have zero effect on the recurrent output.
    tamper=scene._replace(focus=~scene.focus,drop=scene.drop+1)
    changed=pad.observe(tamper,state)[0]
    assert ck.differences(obs,changed)==0.
    first=net.tick(obs,state.live)
    gap=ck.differences(first,net.tick(changed,state.live))
    assert gap==0. and ck.differences(lens,first[1].lens)==0.
    again=obs._replace(fresh=~obs.fresh,age=obs.elapsed)
    assert obs.fresh.all()
    patch,second=net.observe_field(again,first[1])
    assert ck.differences(lens[:,:6],second[:,:6])==0.
    assert torch.equal(second[:,6],lens[:,6]+obs.elapsed)
    assert torch.equal(patch.pixels,local.pixels)
    return dict(rows=len(lens),hidden_gap=gap,lens_gap=0.,patch_gap=0.,age=True)


@torch.no_grad()
def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Frame)
    seed=net.core.seed
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    start=ORIGIN+seed
    settings=dict(at=now(),checkpoint=ck.reference(ck.locate(a.checkpoint)),seed=seed,
                  origin=start,device=a.device,groups=GROUPS,batch=a.batch,
                  dimensions=net.dimensions(net.initial(1)),stage=d["config"]["stage"],usd=0,
                  os_input=False,sources=ck.source())
    ck.record(out/"settings.json",settings)
    measures=[]
    checks=None
    for j,(mode,n,side,method) in enumerate(GROUPS):
        pad=Owner(a.device,method)
        assert n%a.batch==0 and a.batch%4==0
        text=conversation(n)[0][0]
        rows=[]
        digest=hashlib.sha256()
        single=mode=="single"
        for i in range(0,n,a.batch):
            sid=start+1009*j+i
            page=pad.image(text[i:i+a.batch],sid)
            page=page._replace(reveal=page.reveal*0)
            scene,target=board(page,sid,mode,side)
            state=w.initial(net,scene)
            obs=pad.observe(scene,state)[0]
            digest.update(obs.pixels[:,0].cpu().contiguous().numpy().tobytes())
            local,lens=net.observe_field(obs,state.live)
            if i==j==0:
                checks=exercise(net,pad,scene,state,obs,local,lens)
            for pos,s in zip(target.tolist(),lens.tolist(),strict=True):
                x,y,k,score,rival,enabled,age=s
                found=bool(enabled)
                right=found and [x,y]==pos and k*8==side
                centre=[(WIDTH-NATIVE)//2,(HEIGHT-NATIVE)//2]==pos and side==128
                rows.append(dict(index=len(rows),true=pos if mode!="missing" else None,
                     selected=[x,y],size=k*8,response=score,rival=rival,found=found,
                     fixed_exact=centre and single,correct=right if single else not found))
        good=sum(z["correct"] for z in rows)
        accepted=sum(z["found"] for z in rows)
        base=sum(z["fixed_exact"] for z in rows)
        record=dict(mode=mode,n=n,side=side,method=method,origin=start+1009*j,
                    found=accepted,correct=good,fixed=base,passed=good>=(.98 if single else 1)*n,
                    fingerprint=digest.hexdigest())
        measures.append(record)
        ck.record(out/f"receptor_{j}.json",dict(**record,rows=rows))
        print(mode,side,method,good,n,"found",accepted,"fixed",base,flush=True)
    ck.record(out/"probe.json",dict(seed=seed,measures=measures,checks=checks,
           ordinary=all(x["passed"] for x in measures[:4]),scaled=all(x["passed"] for x in measures[4:])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch",type=int,default=4)
    run(p.parse_args())
