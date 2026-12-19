"""Two-page owner messages on the actual learned key path, in simulation only."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from folio import Folio,inherited
from leaf import TESTS
import leaf_world as w
import mirror_visits as grade
import mirror_window as ui
from paper_window import Pad
from penpal import hash_tensor
from postmark import symbols
import release
from runtime import copy
import six_test as six
from thread_test import decoded
import thread_world as tw
from trainer import now


COUNT=len(ui.EVENTS)


class Reader(ui.Roll):
    """Read-only meters of changed committed rows, after a full policy step."""
    def step(self):
        after,row=ui.step(self.net,self.pad,self.screen,self.state)
        difference=(symbols(self.state)!=symbols(after)).flatten(2).any(2)
        copy(self.state,after)
        return torch.cat((row,difference),1)

    def run(self,screen,state,n=w.FINAL):
        copy(self.state,state)
        copy(self.screen,screen)
        buffer=screen.frame.new_empty(n,len(state.t),COUNT+6)
        for j in range(n):
            if self.graph is None:
                row=self.step()
            else:
                self.graph.replay()
                row=self.tape
            buffer[j].copy_(row)
        return io.detach(self.state,True),buffer.transpose(0,1)


def finish(pad,screen,trace,end,questions,acceptable,mode,kind):
    goals=[options[0] if options else "" for options in acceptable]
    # The two-clause acknowledgement can mention either active corrected
    # fact. The evaluator re-scores the actual typed choice against it.
    body=trace[:,:,:COUNT]
    def measure():
        return grade.measure(pad,mode,kind,body,goals,questions,end,screen.when.tolist())
    trials=measure()
    for i,row in enumerate(trials):
        if row["seen"] in acceptable[i]:
            goals[i]=row["seen"]
    trials=measure()
    edits=trace[:,:,COUNT:].bool().cpu()
    obs=body.long().cpu()
    for i,r in enumerate(trials):
        used=obs[i,:,ui.EVENTS.index("read")].bool()
        timing=torch.where(used)[0]
        newline=questions[i].index("\n")
        valid=int(timing[newline]) if len(timing)>newline and r["heard"][:newline+1]==questions[i][:newline+1] else -1
        r["newline"]=valid
        r["edits"]=edits[i].nonzero().tolist()
        r["begins"]=torch.where(obs[i,:,ui.EVENTS.index("begin")])[0].tolist()
        raw=torch.where(obs[i,:,ui.EVENTS.index("raw")])[0]
        r["first_raw"]=int(raw[0]) if len(raw) else -1
        r["raw_ticks"]=raw.tolist()
        # No response is permitted until the actual question has been
        # read and the answer marker is visible.
        r["authorized"]=bool(r["read"] and mode!="foreign")
        if kind=="claims":
            stops=obs[i,:w.FIRST,ui.EVENTS.index("begin")]
            head=obs[i,:w.FIRST,ui.EVENTS.index("symbol")][used[:w.FIRST]]
            heard="".join(pad.charset[x] for x in head.tolist())
            r["first_read"]=heard
            r["first_page"]=(heard==("" if mode=="foreign" else questions[i][:48])
                                   and not stops.any() and not (raw<w.FIRST).any())
            r["first_page"]=bool(r["first_page"])
    return trials


def names(state):
    return [list(x) for x in zip(*(decoded(state.live.charges,k) for k in tw.ROLES),strict=True)]


def single(pad,loop,net,state,rows,step):
    text,answer=map(list,zip(*rows,strict=True))
    screen=ui.sheet(pad,text,w.LIGHT+step,"clean",ui.palette(pad))
    start=ui.begin(net,screen,state)
    if state is not None:
        assert state.live is start.live and state.body is start.body
    check=grade.hidden(net,pad,screen,start._replace(t=screen.reveal))
    end,trace=loop.run(screen,start)
    detail=finish(pad,screen,trace,end,text,[[x] for x in answer],"clean","ordinary")
    return end,dict(frame=hash_tensor(screen.frame),check=check,turns=detail,bank=names(end))


def claims(pad,loop,net,state,group,which):
    mode="foreign" if which=="foreign" else "clean"
    text=[g["message"] for g in group]
    first,last=w.spread(pad,text,mode)
    start=ui.begin(net,first,state)
    assert start.body is state.body and start.live is state.live
    check=grade.hidden(net,pad,first,start._replace(t=first.reveal))
    mid,left=loop.run(first,start,w.FIRST)
    # The display changes on a fixed clock. Nothing else is reset.
    again=mid._replace(t=torch.zeros_like(mid.t))
    check=max(check,grade.hidden(net,pad,last,again._replace(t=last.reveal)))
    after,right=loop.run(last,again)
    whole=torch.cat((left,right),1)
    ack=[z["ack"] for z in group]
    detail=finish(pad,last,whole,after,text,ack,mode,"claims")
    return after,dict(frame=hash_tensor(first.frame),continuation=hash_tensor(last.frame),
                 check=check,turns=detail,bank=names(after),middle=names(mid))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    release.legacy().cl.FAST["on"]=False
    net,weights=assembly.load(a.checkpoint,a.device)
    method=weights["config"]["stage"].removeprefix("rehearse_")
    src=parent_check(a.checkpoint,method+".json")
    assert type(net) is {"folio":Folio,**TESTS}[method]
    base=src if method=="folio" else parent_check(src["parent"],"folio.json")
    inherited(base,parent_check)
    assert method=="folio" or src["source"]==base["sha256"]
    assert src["seed"]==base["seed"]==net.core.seed
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    profile=w.plans()
    meta=dict(seed=src["seed"],method=method,checkpoint=a.checkpoint,sha256=src["sha256"],
              device=a.device,parent=base["sha256"],origin=w.ORIGIN,light=w.LIGHT,
              first=w.FIRST,last=w.FINAL,n=w.N,proof=six.fingerprint(profile),
              updates=0,os_input=False,usd=0.)
    ck.record(root/"settings.json",dict(**meta,at=now(),sources=ck.source(),profile=profile))
    start=time.perf_counter()
    pad=Pad(a.device)
    s=ui.sheet(pad,[row["intro"][0][0] for row in profile],w.LIGHT,"clean",ui.palette(pad))
    loop=Reader(net,pad,s)
    intro=[]
    state=None
    for j in range(2):
        state,record=single(pad,loop,net,state,[r["intro"][j] for r in profile],j)
        intro.append(record)
    ck.record(root/"intro.json",intro)
    virgin=io.detach(state,True)
    questions=None
    for j,which in enumerate(w.CASES):
        group=[x["cases"][j] for x in profile]
        after,record=claims(pad,loop,net,state,group,which)
        study=[record]
        for k in (0,1):
            after,answer=single(pad,loop,net,after,[p["ask"][k] for p in group],4+k)
            study.append(answer)
        assert ck.differences(state,virgin)==0.
        frames=[x["frame"] for x in study[1:]]
        if questions is None:
            questions=frames
        assert questions==frames
        ck.record(root/(which+".json"),dict(case=which,turns=study))
        print(net.core.seed,method,which,[sum(r["complete"] for r in x["turns"]) for x in study],
                  round(time.perf_counter()-start,2),flush=True)
    ck.record(root/"leaf_exam.json",dict(**meta,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(p.parse_args())
