"""Compare uniqueness responses on synthetic palettes. No devices or control labels."""
from pathlib import Path
import sys
import argparse
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from types import SimpleNamespace
import assembly
import checkpoint as ck
from fit_mature import parent_check
from folio_origin import lesson
from lucid import Lucid
import ribbon_probe as test
from trainer import now


def lights(seed):
    origin,_,_,group=test.atlas.setup(4)
    yield origin,group,True
    for source in (24270017,24290023):
        key=source+1009*seed
        yield key,test.fresh(key,256),False


def scenes(seed):
    for origin,group,reference in lights(seed):
        board=test.world.desktop(group,origin,"cpu")
        for style in (("ordinary",) if reference else ("ordinary","same","exact")):
            ids=[i for i,r in enumerate(group) if style=="ordinary" or r["alt"] in (8,9)]
            for j in range(0,len(ids),16):
                indices=ids[j:j+16]
                selected=[group[i] for i in indices]
                part=type(board)(*(a[indices] for a in board))
                for mode in test.MODES:
                    img,rgb,rows=test.frames(part,selected,style,mode)
                    destination=[r["mix"].index(r["alt"]) for r in selected]
                    where=part.ribbon[torch.arange(len(rows)),destination].round().long()
                    for condition in ("away","covered"):
                        data=img.float()/255.
                        hand=where if condition=="covered" else torch.full_like(where,96)
                        for i,(x,y) in enumerate(hand.tolist()):
                            data[i,:,y-1:y+2,x-1:x+2]=.98
                        cases=[dict(origin=origin,reference=reference,style=style,mode=mode,cursor=condition,
                                index=k,colour=e["target"],invisible=e["hidden"]) for e,k in zip(rows,indices,strict=True)]
                        yield data,hand.float(),rgb.float()/255.,cases


def survey(baseline,net,seed):
    for pixels,hand,wanted,rows in scenes(seed):
        # The colour is deliberately supplied for this optical-only study.
        setting=torch.cat((torch.ones_like(wanted[:,:1]),wanted),1)
        stub=SimpleNamespace(pause=SimpleNamespace(talk=SimpleNamespace(offer=setting)))
        view=SimpleNamespace(cursor=hand,pixels=pixels)
        plain=baseline.confidence(view,stub)
        filtered=net.confidence(view,stub)
        assert plain.shape==filtered.shape==(len(rows),1)
        for i,item in enumerate(rows):
            yield dict(**item,old=plain[i,0].item(),new=filtered[i,0].item())


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    began=time.perf_counter()
    parent=parent_check(args.checkpoint,"lucid.json")
    lesson(parent,parent_check)
    seed=parent["seed"]
    net,_=assembly.load(args.checkpoint,"cpu")
    before,_=assembly.load(parent["checkpoint_parent"],"cpu")
    assert type(net) is Lucid and before.core.seed==net.core.seed==seed
    assert ck.differences(before.state_dict(),net.state_dict())==0.
    root=ck.private(args.name)
    root.mkdir(exist_ok=False)
    ck.record(root/"settings.json",dict(seed=seed,checkpoint=args.checkpoint,at=now(),sources=ck.source(),
             old=parent["source"],new=parent["sha256"],updates=0,device="cpu",usd=0.,os_input=False))
    rows=list(survey(before,net,seed))
    ck.record(root/"optics.json",dict(seed=seed,rows=rows,seconds=time.perf_counter()-began))
    for k in ("old","new"):
        mis=[r for r in rows if (r[k]>=.5)!=(r["mode"]=="single" and not r["invisible"])]
        print(seed,k,len(rows),len(mis),sum(r[k]>=.5 for r in mis),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
