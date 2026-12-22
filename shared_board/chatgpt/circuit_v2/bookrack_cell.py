"""Two signed time constants vote for a page. No access to its content before the vote."""
import numpy as np
import torch
from bookrack_cases import DECAY,RIDGE,FITS,DRAFT,NOTE,WAIT,VOCAB,SEED
from bookendr_cell import narrow

WIDTH=2*VOCAB+1


def pieces(sheet):
    cells=sheet.pieces.cpu().numpy()
    rows=[]
    for group in cells:
        rows.append([tuple(int(x) for x in word if x>=8) for word in group if int(word[0])>=8])
    return rows


def cues(rows,rate):
    # Accumulate sufficient statistics only while fitting. Never train on filenames or documents.
    x=np.zeros((len(rows),WIDTH),np.float64)
    for j,words in enumerate(rows):
        n=len(words)
        for u,word in enumerate(words):
            for k in word:
                x[j,k]+=1./len(word)
                x[j,VOCAB+k]+=rate**(n-1-u)/len(word)
    x[:,-1]=1.
    return x


def fit(rows,labels,i):
    y=np.eye(3)[labels]*2.-1.
    scramble=y[np.random.default_rng(SEED+997*i).permutation(len(y))]
    weights={}
    for key in FITS:
        x=cues(rows,1. if key=="uniform" else DECAY)
        z=x@x.T+np.eye(len(x))*RIDGE
        target=scramble if key=="shuffled" else y
        weights[key]=x.T@np.linalg.solve(z,target)
        assert weights[key].shape==(WIDTH,3) and np.isfinite(weights[key]).all()
    return weights


def vote(words,w,rate):
    # Six ephemeral currents in the same transition, discharged at the end of a cue.
    a=np.zeros(3,np.float64)
    b=np.zeros(3,np.float64)
    for word in words:
        pins=np.asarray(word)
        a+=w[pins].mean(0)
        b=rate*b+w[pins+VOCAB].mean(0)
    return a+b+w[-1]


def policy(rows,weights,mode):
    rate=1. if mode=="uniform" else DECAY
    levels=np.stack([vote(x,weights[mode],rate) for x in rows])
    assert np.isfinite(levels).all()
    two=np.partition(levels,1,axis=1)
    margin=two[:,2]-two[:,1]
    return np.where(margin>1.e-9,levels.argmax(1),WAIT).tolist(),levels


def read(writer,stage,actions,observe):
    # Start with an empty sheet. Receive exactly one selected page on a look.
    from marginalia_cell import ROWS,TOTAL,GAIN,sheets
    ordinary,body,cue=stage
    assert len(actions)==len(ordinary)
    assert all(m in (DRAFT,NOTE,WAIT) for m in actions)
    shots=[observe(j,m) if m!=WAIT else np.empty(0,dtype=np.int16)
           for j,m in enumerate(actions)]
    sheet=sheets([writer.pins.encode(q) for q in shots])
    cut=torch.tensor(actions).eq(DRAFT)[:,None,None]
    inputs=tuple(torch.where(cut,v,q) for q,v in zip(sheet,narrow(*sheet),strict=True))
    field=writer.field
    bank=field.deposit(*inputs)
    permit=torch.tensor(actions).ne(WAIT)
    gate=permit.float()*GAIN
    seen=field.attend(bank.view(-1,ROWS,TOTAL),cue)._replace(enable=gate)
    drive=field.currents(seen)
    logits=field.combine(ordinary,drive,0)
    assert not bank[~permit].ne(0).any()
    assert torch.equal(logits[~permit],ordinary[~permit])
    state=(bank.flatten(1),seen.value.flatten(1),gate[:,None],
           seen.release[:,None],seen.level[:,None].gt(0.).float())
    return logits,body+(state,)
