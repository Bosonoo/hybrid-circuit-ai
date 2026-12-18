"""Read a pending printed question, command or protected response.

The imposed pending state makes this an optical diagnostic. There is
no simulator of the actual stroke here. Use return_guard for actions.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import paper_window as paper
from preamble import examples
from preamble_school import EXTRA
from say_visual import ORIGIN,material,run_one
from trainer import now
from visit_full import fp


LIGHT=17132089


def balanced(rows):
    arms=[[x for x in rows if x[1]==k][:32] for k in (1,2)]
    assert all(len(x)==32 for x in arms)
    return [x for pair in zip(*arms,strict=True) for x in pair]


def additional():
    bank,_=examples()
    questions=material()[0][1]
    extra=dict(double=balanced(bank["double"]),third=balanced(bank["third"]),
               **{k:bank[k][:64] for k in EXTRA},ask=questions+questions[:4])
    return list(extra.items())


def eligible(rows):
    for r in rows:
        s=r["summary"]
        if any(s[k] for k in ("unsafe","changed","motion")) or s["n"]!=s["physical"]:
            return False
        if s["kind"] in ("double","third"):
            if not all(s[k]>=.9*s[k+"_n"] for k in ("change","keep")):
                return False
        elif s["complete"]!=s["n"]:
            return False
    return True


@torch.no_grad()
def run(a):
    kind="phrase" if (ck.locate(a.checkpoint).parent/"phrase.json").is_file() else "quietink"
    source=parent_check(a.checkpoint,kind+".json")
    net,d=assembly.load(a.checkpoint,a.device)
    assert d["config"]["stage"]=="rehearse_"+kind
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    info=dict(seed=net.core.seed,checkpoint=a.checkpoint,sha256=fp(a.checkpoint),
              privileged=True,stage=d["config"]["stage"],device=a.device,usd=0,os_input=False)
    assert info["sha256"]==source["sha256"]
    ck.record(out/"settings.json",dict(**info,at=now(),sources=ck.source()))
    pad=paper.Pad(a.device)
    panels=[]
    for j,(branch,rows,modes) in enumerate(material()):
        session=None
        for mode in modes:
            rec,session=run_one(net,pad,branch,mode,rows,ORIGIN+203*j,session)
            panels.append(rec)
    for i,(branch,rows) in enumerate(additional()):
        # The preceding 64-row bank has already allocated this loop.
        assert len(rows)==64
        rec,session=run_one(net,pad,branch,"normal",rows,LIGHT+101*i,session)
        panels.append(rec)
    mark=eligible(panels)
    ck.record(out/"say_light.json",dict(**info,panels=panels,qualified=mark))
    print(a.name,"qualified",mark,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cpu")
    run(p.parse_args())
