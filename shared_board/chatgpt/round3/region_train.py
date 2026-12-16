"""R3TR. Identical histories and reset parameters across region controls."""
import argparse
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from region import CODE,build,create,TAGS,checksum
from region_practice import material,STEPS,FRESH,check,lexicon
from trail_train import fit,checks,Lesson,settings,size,batch


def smoke(dev):
    settings()
    print("practice lexicon",len(lexicon()),check(FRESH))
    sizes=[size(build(a+"PE1")) for a in "CG"]
    assert max(sizes)<min(sizes)*1.01
    book,cards,lessons,stamp=material(1,dev,2)
    items=batch(book,cards,lessons[0])
    # Every spelling in the course must have a current, all padding is quiet.
    words=items[0].tokens.long()
    seen=None
    for a in "CG":
        for m in ("PE","PB"):
            tag=a+m+"1"
            model=create(tag,dev,True)
            net=model.control
            assert torch.equal(net.exposure(words).abs().sum(-1)>0,words[...,0]>0)
            v=checksum(net)
            if m=="PE":
                seen=v
            else:
                assert seen==v
            practice=checks(model,items)
            old=checksum(model.body)
            train=Lesson(model,*items,capture=dev=="cuda")
            values=train.update(*items)
            assert torch.isfinite(values).all()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            assert checksum(net)!=v and checksum(model.body)==old
            print(tag,stamp,practice,sizes,values.tolist(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["fit","smoke"])
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    cli.add_argument("--eager",action="store_true")
    opt=cli.parse_args()
    settings()
    if opt.action=="smoke":
        smoke(opt.device)
    else:
        for tag in opt.jobs:
            assert tag in TAGS
            fit(tag,opt.device,not opt.eager,CODE,create,material,Lesson,STEPS)
