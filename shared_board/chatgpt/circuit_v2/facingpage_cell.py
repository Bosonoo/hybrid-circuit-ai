"""FACINGPAGE. Reuse the signed alphabet, local interactions and inherited word output.

Only the simulator owns the document. During use, each fixed pane advances an
unfinished word, a three-word history and a bounded sum of spelling currents.
The examiner counts positions. No position enters the response.
"""
from pathlib import Path
from typing import NamedTuple
import sys
import re
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as rc
import byheart_cell as gain
from inset_cell import signs,Reading,DIGITS,LINES,ascii_light
from turnpage_cell import handback

PANES=288
WIDTH=64
MAX_LETTERS=64
LOOKBACK=3
FEATURES=11
RATE=.18
STEPS=260
POWER=10.
CURRENT=64.
SIGNS=rc.alphabet()
FORM=re.compile(rb"[A-Za-z]+")
MAX_QUESTION=32


class Pulse(NamedTuple):
    signal:np.ndarray
    pieces:np.ndarray
    index:np.ndarray


def seal():
    return [PANES,WIDTH,MAX_LETTERS,LOOKBACK,FEATURES,RATE,STEPS,POWER,CURRENT,
            rc.SEED,gain.RIDGE,gain.COST,MAX_QUESTION,FORM.pattern.decode()]


def charges(words):
    """Parallel calculation of rc.propagate on letter rails for a block."""
    state=np.ones((len(words),WIDTH),dtype=np.float64)
    if words:
        m=max(map(len,words))
        assert m<=MAX_LETTERS
        raw=np.frombuffer(b"".join(s.lower().ljust(m) for s in words),np.uint8).reshape(-1,m)
        for j in range(m):
            live=raw[:,j]!=32
            state[live]=np.roll(state[live],1,axis=1)*SIGNS[raw[live,j]-97]
    return state


def question(text):
    words=FORM.findall(text.encode("ascii"))
    assert 0<len(words)<=MAX_QUESTION and max(map(len,words))<=MAX_LETTERS
    return charges(words)


def letters(port,words):
    ids=np.zeros((len(words),DIGITS),np.int32)
    for i,word in enumerate(words):
        raw=np.frombuffer(word,np.uint8).astype(np.int16)-32
        pieces=port.lexeme(raw)
        order=(pieces+[3])[:DIGITS]
        ids[i,:len(order)]=order
    return ids


def scan(port,views):
    """Consume every observed symbol in order. No document string or future position."""
    hold=b""
    pos=0
    skipped=0
    for light in views:
        assert light.ndim==1 and len(light)<=PANES
        assert not len(light) or (light.min()>=0 and light.max()<95)
        s=(light+32).astype(np.uint8).tobytes()
        start=pos-len(hold)-skipped
        pos+=len(s)
        block=hold+s
        hold=b""
        words,indices=[],[]
        for match in FORM.finditer(block):
            w=match.group()
            # A run longer than the register is clipped at its beginning.
            if match.end()==len(block):
                hold=w[:MAX_LETTERS]
                skipped=(skipped if not match.start() else 0)+len(w)-len(hold)
                break
            words.append(w[:MAX_LETTERS])
            indices.append(start+match.start()+(skipped if match.start() else 0))
        if not hold:
            skipped=0
        yield Pulse(charges(words),letters(port,words),np.asarray(indices,dtype=np.int64))
    if hold:
        yield Pulse(charges([hold]),letters(port,[hold]),np.array([pos-len(hold)-skipped],np.int64))


def local(x,q,earlier):
    """Local history and its activity against all question contacts at once."""
    assert earlier.shape==(LOOKBACK,WIDTH)
    both=np.concatenate((earlier,x))
    s=np.einsum("ij,kj->ik",both,q)/WIDTH
    now=s[3:]
    prev=s[2:-1]
    prev2=np.pad(s[1:-2],((0,0),(1,0)))[:,:len(q)]
    prev3=np.pad(s[0:-3],((0,0),(2,0)))[:,:len(q)]
    features=(now,prev,prev2,prev3,(prev+prev2)*.5,(prev+prev2+prev3)/3.,
              prev*prev2,prev*prev2*prev3,prev2*prev3,now*prev,now+prev+prev2)
    return np.stack([u.max(1) for u in features],1),both[-LOOKBACK:].copy()


def example(pulses,q,offset):
    """Position supervision exists only while fitting the contact."""
    prior=np.zeros((LOOKBACK,WIDTH))
    xs=[]
    indices=[]
    for p in pulses:
        x,prior=local(p.signal,q,prior)
        indices.extend(p.index.tolist())
        xs.append(x)
    if offset not in indices:
        return None
    return np.concatenate(xs),indices.index(offset)


def learn(examples,seed):
    """Fit one shared log-conductance. Compete with a neutral leak at zero."""
    assert examples
    size=len(examples)
    width=max(len(x) for x,_ in examples)
    xs=np.zeros((size,width,FEATURES))
    masked=np.ones((size,width),bool)
    rows=[]
    rng=np.random.default_rng(seed)
    for j,(x,y) in enumerate(examples):
        assert len(x)>1 and 0<=y<len(x)
        xs[j,:len(x)]=x
        masked[j,:len(x)]=False
        rows.append([y,(y+int(rng.integers(1,len(x))))%len(x)])
    obs=torch.tensor(xs,dtype=torch.float64)
    mask=torch.tensor(masked)
    target=torch.tensor(rows,dtype=torch.long)
    coeff=torch.zeros(FEATURES,2,dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.Adam([coeff],lr=RATE,foreach=False)
    trace=[]
    for step in range(1,STEPS+1):
        logits=(obs @ coeff).masked_fill(mask[:,:,None],-torch.inf)
        scores=torch.cat((logits,torch.zeros(size,1,2,dtype=logits.dtype)),1)
        each=-scores.log_softmax(1).gather(1,target[:,None]).mean((0,1))
        loss=each.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(coeff.grad).all()
        hits=scores.detach().argmax(1).eq(target).sum(0)
        trace.append(dict(step=step,loss=float(each[0].detach()),fake=float(each[1].detach()),
              hits=int(hits[0]),moved=int(hits[1]),norm=float(coeff.grad.norm())))
        optimizer.step()
    return dict(learned=coeff[:,0].tolist(),scramble=coeff[:,1].tolist(),trace=trace,
                rows=size,places=sum(len(x) for x,y in examples))


def evidence(pulses,q,coef,alphabet):
    prior=np.zeros((LOOKBACK,WIDTH))
    count=0
    z=np.zeros((DIGITS,LINES))
    total=1.
    high=-1.e9
    index=-1
    for p in pulses:
        if not len(p.signal):
            continue
        local_x,prior=local(p.signal,q,prior)
        drive=np.einsum("ij,j->i",local_x,coef).clip(-CURRENT,CURRENT)
        g=np.exp(drive)
        values=alphabet[p.pieces]*(p.pieces!=0)[:,:,None]
        z+=np.einsum("i,ijk->jk",g,values)
        total+=float(g.sum())
        # Observer only. No winner or address is fed to the circuit.
        j=drive.argmax()
        if drive[j]>high:
            high=float(drive[j])
            index=int(p.index[j])
        count+=len(g)
    z/=total
    assert np.isfinite(z).all() and np.abs(z).max()<=1.+1e-10
    return z.astype(np.float32),dict(contacts=count,winner=index,high=high,
                 share=float(np.exp(high)/total),leak=1./total,magnitude=float(np.abs(z[0]).mean()))


def connect(writer,stage,word,permit,release):
    """One transient ten-position spelling, preserving the original autoregressive loop."""
    first,body,_=stage
    values=torch.from_numpy(word)
    assert values.shape==(len(first),DIGITS,LINES)
    gate=permit.float()*POWER
    assert not values[~permit].any()
    level=values[:,0].abs().mean(1)
    seen=Reading(values,None,gate,gate if release else -gate,level)
    if release:
        seen=handback(seen,writer.field.currents)
    score=writer.field.combine(first,writer.field.currents(seen),0)
    assert torch.equal(score[seen.level==0],first[seen.level==0])
    # Preserve the bank layout expected by the old model. No stored page index.
    bank=writer.field.initial(len(first)).flatten(1)
    assert not bank.ne(0.).any()
    sample=bank,seen.value.flatten(1),gate[:,None],seen.release[:,None],seen.level.gt(0.)[:,None].float()
    return score,body+(sample,)


def snapshot(x,stage):
    m=stage[2].double()
    assert m.shape[1:]==(32,72) and x.shape[1]==7
    v=m.sum(1)/m[:,:,-1].sum(1,keepdims=True).clamp_min(1)
    return torch.cat((x.double(),v),dim=-1).numpy()


def columns(x):
    return dict(choice=x,random=x,confidence=x[:,2:7],wording=np.concatenate((x[:,:2],x[:,7:]),1))


def learn_gate(rows,seed):
    x=np.array([t["pre"] for t in rows],np.float64)
    gain_step=np.array([t["gain"] for t in rows],np.float64)
    other=np.random.default_rng(seed).permutation(gain_step)
    return {k:gain.fit(a,other if k=="random" else gain_step).tolist() for k,a in columns(x).items()}


def select(x,w):
    return {k:gain.predict(a,np.array(w[k],np.float64)) for k,a in columns(x).items()}
