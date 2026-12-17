"""Counterfactual examiner only. Never count as a deployment score."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import visit_full
import paper_window as w
import checkpoint as ck
import assembly

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    checkpoint=ck.reference(ck.locate(a.checkpoint))
    net,d=assembly.load(checkpoint,a.device)
    pad=w.Pad(a.device)
    pad.show_cursor=False
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=net.core.seed,checkpoint=checkpoint,os_input=False,
              diagnostic="hidden cursor in page window",sources=ck.source()))
    for o in visit_full.ORIGINS:
        visit_full.run(net,pad,d,checkpoint,folder,o,"hidden",a.device)
