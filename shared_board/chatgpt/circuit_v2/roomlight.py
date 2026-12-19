"""Inject only a fixed display condition into direct questions. No actuator."""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint
import release
from book_pad import Pad,feedback
from book_reply import Reader,where,END,OFFSET
from book_stream import digest
from book_train import assign
from desk_words import GROUPS,development


class Fixed(Pad):
    view=0

    def forward(self,tokens,previous=None,current=None):
        if current is not None:
            raise ValueError("no second stimulus")
        lamp=self.project(feedback((tokens==2).long()*self.view))
        return super().forward(tokens,previous,current=lamp)


class Meter(Reader):
    @torch.inference_mode()
    def generate(self,prompts,state=None,limit=48):
        # Reader.generate with the identity of an attempted control recorded.
        logits,state=self.advance(prompts,state)
        rows=[[] for _ in prompts]
        end=[-1]*len(rows)
        active=torch.ones(len(rows),device=self.device,dtype=torch.bool)
        for _ in range(limit):
            ids=torch.where(active,logits.argmax(-1),-1)
            for i,k in enumerate(ids.tolist()):
                if k>=OFFSET:
                    rows[i].append(k)
                elif k>=0:
                    end[i]=k
            logits,candidate=self.net(ids.clamp_min(0)[:,None],state)
            logits=logits[:,0]
            state=where(active&((ids==END)|(ids>=OFFSET)),candidate,state)
            active=active&(ids>=OFFSET)
            if not active.any():
                break
        return [dict(text=self.decode(r),n=len(r),contact=k,
                     reason="end" if k==END else "limit" if k<0 else "control")
                for k,r in zip(end,rows)],state


def run(seed,width,kind):
    directory=release.HOME/("v2workspacepaper" if width=="wide" else "v2workspaceverse")
    src=directory/(kind+width+str(seed))
    alphabet=release.HOME/"v2books/edition1/alphabet.json"
    params=src.with_suffix(".f32")
    d=json.loads(src.with_suffix(".json").read_bytes())
    c=d["plan"]["config"]
    assert c["kind"]=="pad" and seed==c["seed"] and c["alphabet"]==digest(alphabet)
    assert digest(params)==d["progress"][-1]["sha256"]
    net=Fixed(c["size"],fast=False)
    assign(params,net)
    model=Meter(alphabet,net,seed)
    records=dict(model=src.name,seed=seed,width=width,kind=kind,weights=digest(params),
                 code=checkpoint.source(),os_input=False,updates=0,conditions={})
    tests=list(development())
    for light,level in [("dark",0),("chat",3),("notes",4)]:
        begin=time.monotonic()
        net.view=level
        rows={g:model.exact("own",[v for name,_,v in tests if name==g]) for g in GROUPS}
        records["conditions"][light]=dict(level=level,groups=rows,seconds=time.monotonic()-begin)
        print(src.name,light,round(time.monotonic()-begin,3),flush=True)
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",required=True,choices=("base","wide"))
    p.add_argument("--kind",required=True,choices=("pad","bookmark","facing","repeatpad"))
    p.add_argument("--seed",type=int,required=True,choices=(1,2,3))
    args=p.parse_args()
    torch.set_num_threads(1)
    dest=checkpoint.private(f"v2roomlight{args.kind}{args.width}{args.seed}")
    if dest.exists():
        raise FileExistsError("existing evidence")
    body=run(args.seed,args.width,args.kind)
    dest.mkdir(exist_ok=False)
    with (dest/"result.json").open("x",encoding="utf8") as out:
        json.dump(body,out,allow_nan=False)
