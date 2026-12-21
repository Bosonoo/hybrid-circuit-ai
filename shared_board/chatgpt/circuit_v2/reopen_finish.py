"""Resume REOPEN with explicit failed rows when the old editor never opened.

The original program and populated receipts stay unchanged. No model call
is added to a missed visit. The original zero dropped keys is present in
both the case table and independent action replay even for a missed menu.
"""
from pathlib import Path
import argparse
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reopen_run as r


def checked(old,j):
    path=old/("case%d_draft.json"%j)
    old_log=r.load(path)
    if "dropped" in old_log:
        return r.verified(old,j)
    container=old/("case%d.json"%j)
    res=r.load(container)
    row=res["rows"][0]
    check=old/("replay%d.json"%j)
    prior=r.load(check)
    assert row["stage"]==old_log["stage"]=="draft"
    assert prior["stamp"]==r.digest(container)
    assert r.digest(check)==r.load(old/"result.json")["replays"][j]
    assert row["receipt"]==r.digest(path)
    assert r.digest(path.with_suffix(".private"))==row["text"]==old_log["text"]==r.digest_text("")
    assert r.digest(container.with_suffix(".private"))==res["control"]
    assert not any(row[k] for k in ("entered","clean","delivered","submitted","draws","used"))
    assert row["dropped"]==prior["checks"][0]["dropped"]==old_log["used"]==0
    return dict(original=r.digest(container),receipt=row["receipt"],paper=row["text"],
        replay=r.digest(check),typed=0,entered=row["entered"],submitted=row["submitted"],
        wrong=row["typed_wrong"],pane=row["opened"],words=res["physical"]["words"],characters=0,
        ticks=old_log["used"],dropped=row["dropped"],draws=row["draws"]),""


@torch.inference_mode()
def run(root,f,i,c):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases,out,old,cfg,pair,w,bank=r.prepare(root,f,i,c)
    proofs={}
    for j in r.ORDER:
        p=out/("case%d.json"%j)
        receipt,text=checked(old,j)
        if "dropped" not in r.load(old/("case%d_draft.json"%j)):
            stamp=r.signature(cfg)
            _,summary=r.papers(cases[j],text)
            if not r.inspect(p,stamp):
                r.pack_private(p,dict(settings=stamp,number=j,prior=receipt,**summary,
                     replies={},views={},seconds=0.,absent_editor=r.digest(Path(__file__))),{})
            result=r.load(p)
            assert result["prior"]==receipt and result["absent_editor"]==r.digest(Path(__file__))
            proofs[str(j)]=r.digest(p)
        else:
            proofs[str(j)]=r.visit(old,cases[j],cfg,pair,w,bank,p)
        z=r.load(p)
        print(f,i,c,j,z["prior"]["typed"],z["eligible"],len(z["replies"]),
              sum(t["legible"] for t in z["views"].values()),round(z["seconds"],1),flush=True)
    r.save(out/"result.json",dict(config=r.signature(cfg),cases=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=r.FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("course",choices=r.COURSES)
    v=cli.parse_args()
    run(v.root,v.family,v.seed,v.course)
