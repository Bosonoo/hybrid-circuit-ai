"""Unaided recall, unrestricted contact ranks, and matched alternatives from one state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,store,signature
from carry_run import batch,change,gap
from galley_run import state_distance,replay
from refrain_run import decode_batch
from refrain_load import fitted
from spindle_load import prepared
from satchel_run import code,arm_banks,contacts,variant
from rollcall_cases import TRIALS,COMMON,KEYS,FILLER,QUESTIONS,CAP,inputs,header

DECKS=("original","fresh")
PHASES=("prior","after")
TOL=1.e-4


def source():
    out=code()
    for f in ("rollcall_run","rollcall_cases"):
        out[f]=digest(Path(__file__).with_name(f+".py"))
    return out


def order(scores,truth):
    # Same first-index tie breaker as torch.argmax.
    assert scores.shape[:-1]==truth.shape
    target=scores.gather(-1,truth[...,None])
    lower=torch.arange(scores.size(-1))<truth[...,None]
    return 1+((scores>target)|((scores==target)&lower)).sum(-1)


def trace(logits,coded,mask):
    assert logits.shape==(*coded.shape,4096)
    assert torch.isfinite(logits).all() and mask[coded[coded>0]].all()
    view=logits.masked_fill(~mask,-torch.inf)
    top=logits.topk(5,-1)
    target=coded.unsqueeze(-1)
    rows=dict(rank=order(logits,coded),printable=order(view,coded),
              best=logits.argmax(-1),visible=view.argmax(-1),
              logp=logits.double().log_softmax(-1).gather(-1,target).squeeze(-1),
              bounded=view.double().log_softmax(-1).gather(-1,target).squeeze(-1),
              gap=logits.amax(-1)-logits.gather(-1,target).squeeze(-1),
              top=top.indices,scores=top.values)
    values={k:v.tolist() for k,v in rows.items()}
    return [{k:v[j][:n] for k,v in values.items()} for j,n in enumerate((coded>0).sum(1).tolist())]


def replay_pair(reader,head,state,words,mask):
    # Use exactly the historical SATCHEL batch size and order.
    opts=[reader.tokens(w)+[3] for w in words]
    coded=batch([opts[j] for k in range(len(opts)) for j in (k,k^1)])
    assert coded.size(1)<=CAP
    expanded=change(state,lambda z:z.repeat_interleave(2,dim=0))
    after,_=reader.net(coded[:,:-1],expanded)
    y=torch.cat((head.repeat_interleave(2,dim=0)[:,None],after),1)
    scores=y.double().log_softmax(-1).gather(-1,coded.unsqueeze(-1)).squeeze(-1)
    values=(scores*(coded>0)).sum(1).reshape(len(opts),2)
    assert torch.isfinite(values).all()
    return values.tolist(),trace(y[::2],coded[::2],mask)


def many(reader,head,state,words,pool):
    # 32 full name probabilities using one query state, in groups of 4x12.
    # Never renormalize over the alternatives. Include stop in all scores.
    choices=[]
    for w in words:
        row=[reader.tokens(s)+[3] for s in (w,*pool["foil"][w]["choices"])]
        assert len(row)==32 and all((z[0],len(z))==(row[0][0],len(row[0])) for z in row)
        choices.append(row)
    values=[]
    for pos in range(0,32,4):
        code=batch([q for row in choices for q in row[pos:pos+4]])
        expanded=change(state,lambda z:z.repeat_interleave(4,dim=0))
        after,_=reader.net(code[:,:-1],expanded)
        y=torch.cat((head.repeat_interleave(4,dim=0)[:,None],after),1)
        v=y.double().log_softmax(-1).gather(-1,code[...,None]).squeeze(-1)
        values.append((v*(code>0)).sum(1).reshape(len(choices),4))
    all_scores=torch.cat(values,1)
    assert torch.isfinite(all_scores).all()
    return all_scores.tolist()


def record(reader,port,arm,deck,k,pool,old,out):
    rows=inputs(pool,deck,k)
    items=[reader.tokens(r["text"]) for r in rows]
    _,s=reader.advance([[0,1,*v,3] for v in items])
    kept=replay(s)
    text=reader.tokens(FILLER)
    _,a=contacts(reader,[2,*text,3],s)
    _,u=contacts(reader,[1,*text,3],s)
    banks=arm_banks(arm)
    versions=dict(now=s,reset=reader.net.initial(12),assistant=a,user=u)
    for alt in COMMON[4:]:
        versions[alt]=variant(u,s,banks,alt)
    assert tuple(versions)==COMMON and state_distance(s,kept)==0
    for form,ask in enumerate(QUESTIONS[KEYS.index(k)]):
        prompt=[1,*reader.tokens(ask),3,2]
        for condition,previous in versions.items():
            key=k+str(form)+"_"+condition
            head,final=contacts(reader,prompt,previous)
            copyhead,restored=replay((head,final))
            assert torch.equal(head,copyhead) and state_distance(final,restored)==0
            guessed,done=decode_batch(reader,(head,final),port.mask,None,CAP,True)
            assert state_distance(final,restored)==0 and torch.equal(head,copyhead)
            if condition=="reset":
                assert all(g==guessed[0] for g in guessed) and max(gap(final))<1.e-5
            if condition=="user" and form==0:
                repeated,again=decode_batch(reader,(copyhead,restored),port.mask,None,CAP,True)
                assert repeated==guessed and state_distance(done,again)==0
            # Truth prefixes and alternatives enter here, only after ordinary generation.
            words=[r["expected"] for r in rows]
            scores,lines=replay_pair(reader,copyhead,restored,words,port.mask)
            names=deck=="original" and k=="name"
            extended=many(reader,copyhead,restored,words,pool) if names else [[] for _ in words]
            assert state_distance(final,restored)==0 and torch.equal(head,copyhead)
            block=[]
            for i,v in enumerate(guessed):
                if deck=="original":
                    prior=old[key][i]
                    assert prior["greedy"]==v,(key,i)
                    assert max(abs(x-y) for x,y in zip(scores[i],prior["likelihood"],strict=True))<TOL
                if names:
                    assert abs(extended[i][0]-scores[i][0])<TOL,(key,i,extended[i][0],scores[i][0])
                block.append(dict(greedy=v,likelihood=scores[i],trace=lines[i],many=extended[i]))
            out[deck+"_"+key]=block
    assert state_distance(s,kept)==0


@torch.inference_mode()
def run(root,phase,arm,seed,pooldoc):
    model=arm[4:]+str(seed)
    actor,port,proof=(fitted if phase=="prior" else prepared)(root,model,arm[:4])
    tag=phase+arm+str(seed)
    pre=root/("v2satchel"+tag)
    ref=json.loads((pre/"result.json").read_bytes())
    raw=(pre/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==ref["private"] and proof==ref["settings"]["proof"]
    assert ref["settings"]["code"]==code()
    old=json.loads(raw)
    base=root/("v2rollcall"+tag)
    base.mkdir(exist_ok=True)
    pool=pooldoc["pool"]
    cfg=dict(arm=arm,phase=phase,seed=seed,code=source(),settings=signature(pooldoc),
             proof=proof,receipt=ref["private"],tolerance=TOL)
    receipt=base/"result.json"
    if receipt.exists():
        assert json.loads(receipt.read_bytes())["settings"]==cfg
        return
    for v in pool["fresh"].values():
        for word in v:
            assert actor.tokens(word)==[u+8 for u in actor.codec.encode(word).ids]
    t=time.monotonic()
    out={}
    for deck in DECKS:
        for k in KEYS:
            record(actor,port,arm,deck,k,pool,old,out)
            print(tag,deck,k,len(out),round(time.monotonic()-t,3),flush=True)
    data=json.dumps(out,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    p=base/"rows.private"
    if p.exists():
        assert p.read_bytes()==data
    else:
        with p.open("xb") as f:
            f.write(data)
    store(receipt,dict(settings=cfg,seconds=time.monotonic()-t,private=sha256(data).hexdigest(),
                       blocks=len(out)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--phase",choices=PHASES)
    cli.add_argument("--arm",choices=TRIALS)
    cli.add_argument("--seed",choices=(1,2,3),type=int)
    a=cli.parse_args()
    pooldoc=json.loads((a.root/"v2rollcallpool/sources.json").read_bytes())
    assert pooldoc["header"]==header(a.root) and signature(pooldoc["pool"])==pooldoc["items"]
    for arm in TRIALS:
        for seed in (1,2,3):
            for phase in PHASES:
                if (a.phase in (None,phase) and a.seed in (None,seed) and
                    a.arm in (None,arm)):
                    run(a.root,phase,arm,seed,pooldoc)
