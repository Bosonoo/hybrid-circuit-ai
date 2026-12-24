"""FULLSTOP. No lexical feedback other than the model's own output."""
import sys
from pathlib import Path
from time import monotonic
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import firsttell_run as revised
import braidr_run as parent
from braidr_run import w,data,tokenizer,cards,Clock,freeze,draw,prepare,readback
from lampdesk_cases import ASK
from flyloop_run import save

ARMS=("normal","forward")
PATHS=("full","forecast","inner","role")
FORMS={"original":ASK[0],"second":ASK[1],"brief":ASK[0]+" One word.","short":ASK[1]+" One word.",
       "hero":"Who is the hero? Just the name.","sum":"What is two plus two? One word."}
PROBES=tuple((a,"full")for a in FORMS)+tuple(("original",b)for b in PATHS[1:])


def source(h,i,a):
    assert i in (1,2,3)and a in ARMS
    if a=="forward":return revised.root(h,i,a)
    return parent.root(h,i,"twice")


def folder(h,i,a):return h/f"v2fullstop{i}"/a


class Switch(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        self.path="full"

    def initial(self,n):return self.net.initial(n)

    def intake(self,state,seen):
        assert self.path=="full"
        return self.net.intake(state,seen)

    def forward(self,token,state):
        m=self.net
        if self.path=="full":return m(token,state)
        assert self.path in PATHS
        raw,tail=m.writer.stage(token,state[1:])
        fixed=m.writer.read(raw,token,tail)
        sense=m.writer.interaction.feature(raw,token[:,0].eq(2))
        delta=m.layer.speak(sense,state[0][1])
        change=torch.zeros_like(fixed).index_copy_(-1,m.layer.cols,delta)
        value={"forecast":raw,"inner":fixed,"role":raw+change}[self.path]
        return value[:,None],(state[0],)+tail


def trials(clock,mask,tok,state,prior,back):
    start=freeze(state)
    assert start==prior["story"]["end"]
    results={}
    seqs={}
    for q,where in PROBES[::-1]if back else PROBES:
        words=[v+8 for v in tok.encode(FORMS[q]).ids]
        assert readback(tok,words)==FORMS[q]
        if q not in seqs:
            ready,auth=prepare(clock,tok,[[1,*words,3,2]for _ in range(12)],state)
            seqs[q]=ready,auth
        ready,auth=seqs[q]
        assert auth["acquired"]==freeze(ready)
        clock.net.path=where
        rec,end=draw(clock,mask,ready)
        clock.net.path="full"
        assert freeze(end)==rec["end"]and freeze(ready)==auth["acquired"]and freeze(state)==start
        if q=="original":
            assert auth==prior["name_post"]
            # Only the output layer changes. All internal state must match before sampling.
            assert rec["start"]==prior["name"]["start"]
            if where=="full":assert rec==prior["name"]
        results[q+"_"+where]=dict(after=auth["acquired"],prompt=auth["post"],output=rec)
    return results


def saved(p,data,again):
    if not p.exists():
        assert not again
        with p.open("xb")as f:np.save(f,data.cpu().numpy(),allow_pickle=False)
    x=torch.from_numpy(np.load(p,allow_pickle=False))
    assert torch.equal(x,data)
    return x


@torch.no_grad()
def run(h,i,a,phase):
    t=monotonic()
    data.check(h)
    src=source(h,i,a)
    ref=w.read(src/"replay.json")["proof"]
    assert ref==w.read(src/"exam.json")["proof"]
    m,book,extra,policy=parent.load(h,i,"twice")if a=="normal"else revised.load(h,i,a)
    assert policy.items()<=ref.items()
    tok=tokenizer(h)
    deck=cards(tok,book,extra)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    noise=torch.tensor(book["noise"],dtype=torch.float64)[:,:12]
    clock=Clock(Switch(m),"cpu")
    assert ref["deck"]==w.stamp(deck)and ref["clock"]==clock.proof
    proof=dict(seed=i,arm=a,start=w.digest(src/"replay.json"),net=ref["net"],
        prompts=w.stamp(FORMS),code=w.digest(Path(__file__)),params=ref["total"],
        state=clock.buf.size(1),clock=clock.proof,saved={},runs={})
    dst=folder(h,i,a)
    dst.mkdir(parents=True,exist_ok=True)
    assert not (dst/(phase+".json")).exists()
    back=phase=="replay"
    quick=phase=="check"
    if back:previous=w.read(dst/"exam.json")["proof"]
    for j in ((0,)if quick else range(4)[::-1]if back else range(4)):
        data.free(h)
        name="return_"+str(j)
        p=src/(name+".json")
        assert w.digest(p)==ref["panels"][name]
        row=w.read(p)
        state=None
        for n,which in enumerate(("job","hello","story")):
            ready,auth=prepare(clock,tok,deck[name][n],state)
            assert row[which+"_post"]==auth
            spoken,state=draw(clock,mask,ready,noise if n==2 else None)
            assert spoken==row[which]
        path=dst/("ending"+str(j)+".npy")
        if not quick:
            state=saved(path,state,back)
            proof["saved"][name]=w.digest(path)
        result=trials(clock,mask,tok,state,row,back)
        proof["runs"][name]=result
        if back:assert result==previous["runs"][name]
        print("FULLSTOP",i,a,phase,name,clock.ticks,round(monotonic()-t,2),flush=True)
    if not quick:
        chk=w.read(dst/"check.json")["proof"]
        assert chk["runs"]=={"return_0":proof["runs"]["return_0"]}
        assert all(proof[k]==v for k,v in chk.items()if k not in ("saved","runs","ticks"))
        proof["check"]=w.digest(dst/"check.json")
    proof["ticks"]=clock.ticks
    assert w.flat(m)==proof["net"]
    if back:assert proof==previous
    save(dst/(phase+".json"),dict(proof=proof,seconds=monotonic()-t))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[4]in ("check","exam","replay")
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
