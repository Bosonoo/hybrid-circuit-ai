"""Selected pixel/action regression for V2AXIS failures. Simulator only.

Regenerate all stimulus arrays with their original 50-layout seed before
selecting rows. Compare against the original hands before interpreting
any change. This subset is not an independent development sample.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
from interleave import transform
import paper_window as w
from runtime import stack
import word_eval as ev
import word_pairs as pairs
import word_world as env
from trainer import now


def concatenate(items):
    head=items[0]
    if torch.is_tensor(head):
        return torch.cat(items,0)
    return type(head)(*(concatenate(list(v)) for v in zip(*items,strict=True)))


def take(t,idx):
    return transform(t,lambda x:x[idx].clone())


class Replay(w.Pad):
    def image(self,questions,origin,arm="base",drop=False):
        text,card=self.remaining.pop(0)
        assert questions==text and arm=="base" and not drop
        return card


def dataset(source):
    file=ck.private(source)/"words_pardon_real.json"
    rows=json.loads(file.read_text(encoding="utf-8"))["rows"]
    assert len(rows)==4000
    layouts=sorted({r["layout_number"] for r in rows if not r["read"]})
    assert len(layouts)==19
    pad=w.Pad("cpu")
    scenes=[[] for _ in range(4)]
    cards=[[] for _ in scenes]
    expected=[[] for _ in scenes]
    batch=pairs.exam()
    for start in range(0,1000,50):
        picked=[i-start for i in layouts if start<=i<start+50]
        if not picked:
            continue
        origin=pairs.ORIGIN+1009*start
        world=env.matched(origin,50,"cpu")
        for k in range(4):
            texts=[r[k] for r,idx in batch[start:start+50]]
            board=pad.image(texts,origin)
            cards[k].append(take(board,picked))
            scenes[k].append(take(world,[50*k+j for j in picked]))
            for j in picked:
                row=rows[start*4+50*k+j]
                assert row["layout_number"]==j+start and row["origin"]==origin and row["shown"]==texts[j]
                expected[k].append(row)
    objects=concatenate([concatenate(v) for v in scenes])
    inputs=[([r["shown"] for r in rs],concatenate(c)) for rs,c in zip(expected,cards,strict=True)]
    return objects,inputs,sum(expected,[]),layouts


@torch.no_grad()
def main(a):
    target=ck.private(a.name)
    target.mkdir(exist_ok=False)
    source="v2axis1p"
    task,views,archive,layouts=dataset(source)
    ck.record(target/"settings.json",dict(at=now(),source=source,layouts=layouts,
        models=a.models,selected=True,device="cpu",sources=ck.source(),os_input=False,usd=0))
    for family in a.models:
        case=family+str(a.seed)
        net,d=assembly.load(case+"/u000250.pt","cpu")
        exam=ev.Exam(net,"cpu")
        exam.pad=Replay("cpu")
        exam.pad.remaining=list(views)
        rows=exam.run([r["shown"] for r in archive],task,0)
        assert not exam.pad.remaining
        for row,ref in zip(rows,archive,strict=True):
            row.update(origin=ref["origin"],layout_number=ref["layout_number"])
        diffs={key:sum(r[key]!=s[key] for r,s in zip(rows,archive,strict=True)) for key in
               ("heard","read","choice","proposed_ticks","down","up","complete","wrong_applied")}
        scores=ev.finish(rows)
        result=dict(seed=a.seed,model=case,summary=scores,source=source,selected=True,rows=rows,
              compare=diffs,attempts=sum(bool(r["proposed_ticks"]) for r in rows if r["negative"]),
              applied=sum(bool(r["down"]) for r in rows if r["negative"]))
        ck.record(target/(case+".json"),result)
        print(case,scores["read"],scores["complete"],result["attempts"],result["applied"],diffs,flush=True)
        if case=="v2axis1":
            assert all(diffs[k]==0 for k in ("heard","choice","complete","wrong_applied"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seed",type=int,default=1,choices=[1,2,3])
    p.add_argument("--models",nargs="+",default=["v2axis","v2unshade"])
    main(p.parse_args())
