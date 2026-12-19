"""Revisit a short physical note. Only the renderer can read the document."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from book_stream import digest
import checkpoint
import release
from leaf_cases import cases,COPY,COLOUR,SALT
from typeset import Typeset
from typeset_trial import Device,visit,restored,delta


class Paper(Device):
    def __init__(self,n):
        super().__init__("cpu",n)
        self.writing=False
        self.sheet=None
        self.note=self.rows.new_zeros(n,54)
        self.used=torch.zeros_like(self.rows)

    def tick(self,net,panel,st,mode):
        after,d=super().tick(net,panel,st,mode)
        if self.writing:
            keep=d["visible"]&(self.used<self.note.shape[1])
            self.note[self.rows[keep],self.used[keep]]=d["char"][keep]
            self.used+=d["visible"].long()
        return after,d

    def render(self,qs,mode):
        # Print the left owner cells separately from the adjoining document.
        # Changing which paper is visible never changes the owner request.
        panel,cells=super().render(qs,mode)
        if self.sheet is None:
            return panel,cells
        if any(len(x)!=40 for x in qs) or self.sheet not in ("self","twin","blank"):
            raise ValueError("surface")
        ix=(self.rows^1) if self.sheet=="twin" else self.rows
        cells[:,40:]=0
        length=self.used[ix].clamp_max(self.note.shape[1])
        if self.sheet=="blank":
            length=length*0
        else:
            cells[:,41:95]=self.note[ix]
        cells[self.rows,41+length]=95
        glyphs=self.faces[self.font[:,None],cells[:,40:]]
        # Change exactly cells 40..95. The observable empty cell separates
        # the request from the paper. There is no question-specific cue.
        grid=panel[:,16:112].view(-1,6,16,16,8).transpose(2,3).contiguous().view(-1,96,16,8)
        grid[:,40:]=self.dark[:,None,None,None]+self.light[:,None,None,None]*glyphs
        panel[:,16:112]=grid.view(-1,6,16,16,8).transpose(2,3).reshape(-1,96,128)
        return panel,cells


def typed(rows):
    return [v["output"] for v in rows]


@torch.inference_mode()
def handle(seed,lex,n):
    start=time.monotonic()
    source=release.HOME/"v2workspacepaper"/f"{lex}wide{seed}"
    net=Typeset(seed,source)
    net.requires_grad_(False)
    deck=Paper(n)
    examples=cases(n)
    done=time.monotonic()
    records={}
    deck.writing=True
    s,records["author"],_=visit(net,deck,[COPY+" "+a for a,b in examples])
    deck.writing=False
    for i,out in enumerate(typed(records["author"])):
        # Audit document provenance using the independent event log. Never
        # use this scorer copy to restore, repair, prompt, or render words.
        assert len(out)==deck.used[i].item()
        assert [ord(c)-32 for c in out[:54]]==deck.note[i,:min(len(out),54)].tolist()
    s,records["aside"],_=visit(net,deck,[COPY+" "+b for a,b in examples],before=s)
    before=restored(s)
    assert delta(s,before)==0
    replay={}
    for kind,question in (("copy",COPY),("colour",COLOUR)):
        for face in ("self","twin","blank","cold"):
            key=kind+"_"+face
            deck.sheet="blank" if face=="cold" else face
            _,records[key],proof=visit(net,deck,[question]*n,before=None if face=="cold" else before,
                                       replay=key=="copy_self")
            replay.update(proof)
            assert delta(s,before)==0
            print(key,sum(v["read"] for v in records[key]),sum(v["finished"] for v in records[key]),
                  round(time.monotonic()-done,3),flush=True)
    return dict(lex=lex,seed=seed,count=n,records=records,used=deck.used.tolist(),replay=replay,
                body=digest(release.HOME/f"v2halo{seed}/deploy.pt"),language=digest(source.with_suffix(".f32")),
                salt=SALT,loading=done-start,elapsed=time.monotonic()-done,os_input=False,updates=0,
                source=checkpoint.source())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    parser.add_argument("--name",required=True)
    parser.add_argument("--lex",choices=("draft","form","answer","switch","practise"),required=True)
    parser.add_argument("--n",type=int,choices=(8,64),default=8)
    args=parser.parse_args()
    torch.set_num_threads(1)
    target=checkpoint.private(args.name)
    target.mkdir(exist_ok=False)
    data=handle(args.seed,args.lex,args.n)
    with (target/"result.json").open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=True)
