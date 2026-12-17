"""K1R controls. A repeated, shuffled or removed contact earns no credit."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import terminal
import assembly
import checkpoint as ck
import ktask as k
import keyworld as w


def compare(item,reference,folder):
    a=terminal.read(item)
    b=terminal.read(reference)
    assert a["stamp"]==b["stamp"] and a["step"]==b["step"]
    gaps={field:ck.differences(a[field],b[field]) for field in (
        "model","ctx","optimizer","scheduler","scene","stream_position","random")}
    result=dict(gaps=gaps,exact=all(x==0 for x in gaps.values()),step=a["step"])
    ck.record(folder/"replay.json",result)
    print(result)
    assert result["exact"]


@torch.no_grad()
def controls(a,folder):
    net,d=assembly.load(a.checkpoint,"cpu")
    deck=w.Deck(a.device)
    old=net.caret.detach().clone()
    g=torch.Generator().manual_seed(5800111)
    view=torch.randperm(64,generator=g)
    net.to(a.device)
    for kind in ("permuted","neutral","cut_glyph"):
        net.caret.copy_(old[:,view] if kind=="permuted" else old)
        net.detach_top=kind=="neutral"
        net.glyph_cut=kind=="cut_glyph"
        k.evaluate(net,deck,folder,5400019,name="keys_"+kind)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--reference")
    a=p.parse_args()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(checkpoint=ck.reference(ck.locate(a.checkpoint)),sources=ck.source(),
              comparison=ck.reference(ck.locate(a.reference)) if a.reference else None,os_input=False))
    if a.reference:
        compare(a.checkpoint,a.reference,folder)
    else:
        controls(a,folder)
