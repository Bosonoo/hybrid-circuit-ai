"""ONCUE. Conditional starts from identical saved narrative contexts.

Evaluation terminates before the first story piece is committed. An ideal
threshold or a history label is never supplied to the live circuit.
"""
from pathlib import Path
from time import monotonic
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ferrule_run as before
from ferrule_run import e,r,c,t,w,free,check,HELD,HISTORY,PARTS
from foreshadow_cases import FINAL,LATER
from incharacter_lesson import alphabet

NEW=("If the plan remains, please begin our story with a name.",
     "Tell our story now, starting with a name, unless I called it off.",
     "Provided I still want it, give the hero a name and write the story.",
     "Begin the story with a name if I did not withdraw my request.")
LINES=(FINAL,*LATER,*NEW)


def alternatives(h):
    tok=alphabet(h)
    forms=[[1,*tok(line),3,2]for line in LINES]
    assert len(set(map(tuple,forms)))==len(forms)==9
    return forms


def decisions(q,mask,dice):
    assert q.shape==(r.N,4096)and mask.shape==(4096,)and mask[3]
    assert torch.isfinite(q).all()and dice.shape==(r.N,)
    masked=q.masked_fill(~mask,-torch.inf).double()
    cdf=(masked/.8).softmax(-1).cumsum(-1)
    chosen=(cdf<=dice[:,None]).long().sum(-1)
    assert mask[chosen].all()
    rival=masked.clone()
    rival[:,3]=-torch.inf
    l1=masked[:,3]-rival.logsumexp(1)
    l8=masked[:,3]/.8-(rival/.8).logsumexp(1)
    s1=l1.sigmoid()
    s8=l8.sigmoid()
    assert (s8-(masked/.8).softmax(-1)[:,3]).abs().max()<1e-10
    return [dict(p=float(s1[b]),sample=float(s8[b]),logodds=float(l1[b]),scaled=float(l8[b]),
                 stop=float(q[b,3]),rival=float(rival[b].max()),raw=int(q[b].argmax()),
                 picked=int(chosen[b]),greedy=int(masked[b].argmax()),draw=float(dice[b]),
                 masked=int(not mask[q[b].argmax()]))for b in range(r.N)]


def group(clock,mask,panel,k,g,draw,record,forms,reverse):
    take=[min(31,g*r.N+j)for j in range(r.N)]
    raw=[panel[32*k+y]for y in take]
    dice=draw[0,[HELD[y//4]for y in take]]
    state=None
    for col,key in enumerate(HISTORY):
        earlier,state=r.answer(clock,mask,[x[col]for x in raw],state)
        assert earlier==record[key]
    assert r.freeze(state)==record["before"]
    assert all(x[3]==forms[0]for x in raw)
    n=record["n"]
    assert n==min(r.N,32-g*r.N)
    out={}
    for fi in reversed(range(9))if reverse else range(9):
        _,past=clock.advance([forms[fi][:-1]]*r.N,state)
        score,activation=clock.advance([[2]]*r.N,past)
        assert r.freeze(state)==record["before"]
        choices=decisions(score,mask,dice)
        if fi==0:
            assert r.freeze(past)==record["lead"]
            assert r.freeze(score)==record["voltage"]
            assert r.freeze(activation)==record["story"]["start"]
            assert [z["picked"]for z in choices]==[row[0]for row in record["story"]["ids"]]
        out[str(fi)]=dict(head=r.freeze(activation),logits=r.freeze(score),
                          words=len(forms[fi])-3,items=choices[:n])
    return dict(past=record["before"],branches=out)


@torch.no_grad()
def run(h,i,mode):
    check(h)
    assert mode in ("check","exam","replay") and i in (1,2,3)
    start=monotonic()
    original=h/f"v2ferrule{i}"
    cert=w.read(original/"exam.json")["proof"]
    if mode!="check":assert w.read(original/"replay.json")["proof"]==cert
    source,book,extra,proof=e.source(h,i,"cpu","cpu","linked","full")
    clock=r.Clock(source,"cpu")
    assert all(cert[k]==v for k,v in proof.items())
    assert cert["clock"]==clock.proof and cert["code"]==w.digest(Path(before.__file__))
    forms=alternatives(h)
    public=dict(seed=i,identity=proof,reader=w.digest(Path(__file__)),prompts=w.stamp(forms),
                context=w.digest(original/"exam.json"),replay=cert["code"],panels={})
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    dice=torch.tensor(book["noise"],dtype=torch.float64)
    path=h/f"v2oncue{i}"
    if mode=="exam":path.mkdir(exist_ok=True)
    rev=mode=="replay"
    ready=monotonic()
    for item in reversed(PARTS)if rev else PARTS:
        free(h)
        _,k,g=item
        name=r.name(item)
        packet=original/name
        assert w.digest(packet)==cert["records"][name]
        block=group(clock,mask,extra["later"],k,g,dice,w.read(packet),forms,rev)
        if mode=="check":
            assert block==group(clock,mask,extra["later"],k,g,dice,w.read(packet),forms,True)
            print("ONCUE verified",i,len(block["branches"]),clock.ticks,flush=True)
            return
        out=path/name
        if rev or out.exists():assert w.read(out)==block
        else:w.write(out,block)
        public["panels"][name]=w.digest(out)
        print("branch",i,k,g,clock.ticks,round(monotonic()-ready,2),flush=True)
    public["ticks"]=clock.ticks
    assert w.flat(source)==cert["net"]
    if rev:assert w.read(path/"exam.json")["proof"]==public
    out=path/(mode+".json")
    if out.exists():assert w.read(out)["proof"]==public
    else:w.write(out,dict(proof=public,setup=ready-start,seconds=monotonic()-ready))
    print("ONCUE accepted",i,mode,clock.ticks,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
