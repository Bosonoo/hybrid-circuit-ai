"""WICK. Replay only self-emitted pieces. The examiner joins word labels afterwards."""
from pathlib import Path
from hashlib import sha256
import json
import re
import numpy as np

WIDTH=4096
DECAY=63/64
PREFIX=32
SCRAMBLE=767241
TERMS=("own","other","item","job")
ARMS=("prior","flat","shuffled")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def contact_order():
    rng=np.random.default_rng(SCRAMBLE)
    perm=np.arange(WIDTH)
    perm[8:]=rng.permutation(perm[8:])
    return perm


def prior(data):
    count=np.zeros(WIDTH,dtype=np.int64)
    complete=0
    for row in data:
        pieces=row&4095
        marks=np.flatnonzero(pieces<8)
        for a,b in zip(marks,marks[1:]):
            if pieces[a]==2 and pieces[b]==3:
                count+=np.bincount(pieces[a+1:b],minlength=WIDTH)
                complete+=1
    assert count.sum()>0 and not count[:8].any()
    return count/count.sum(),int(count.sum()),complete


def practice(h,i,read):
    p=h/f"v2scriptoriumdata{i}"
    cfg=read(p/"settings.json")
    assert cfg["seed"]==i and cfg["batch"]==16 and cfg["steps"]==1024
    f=p/"stream.u16"
    assert cfg["stream"]==digest(f)
    stream=np.fromfile(f,"<u2").reshape(16,cfg["steps"]*cfg["ticks"]+1)
    rates,n,count=prior(stream)
    alpha=h/"v2books"/"edition1"/"alphabet.json"
    assert digest(alpha)==cfg["alphabet"]
    meta=dict(seed=i,pieces=n,turns=count,active=int((rates>0).sum()),
              source=cfg["stream"],profile=sha256(rates.astype("<f8").tobytes()).hexdigest(),
              alphabet=cfg["alphabet"],permutation=SCRAMBLE)
    return rates,alphabet(json.loads(alpha.read_bytes())),meta


def alphabet(doc):
    # Undo a byte-level BPE split without rounding a UTF-8 sequence at piece boundaries.
    assert doc["decoder"]["type"]=="ByteLevel" and doc["model"]["type"]=="BPE"
    vocab=doc["model"]["vocab"]
    assert set(vocab.values())==set(range(WIDTH-8))
    direct=[*range(33,127),*range(161,173),*range(174,256)]
    rem=[i for i in range(256) if i not in direct]
    inv={chr(b):b for b in direct}
    inv.update({chr(256+i):b for i,b in enumerate(rem)})
    units=[b""]*WIDTH
    for tok,j in vocab.items():
        units[j+8]=bytes(inv[c] for c in tok)
    return units


def potentials(ids,rates):
    """Sparse equivalent of the dense trace in units of 1/64, before each piece."""
    perm=contact_order().tolist()
    changed=[0]*WIDTH
    trace=[0.]*WIDTH
    powers=[DECAY**u for u in range(len(ids)+1)]
    local=[]
    other=[]
    for t,j in enumerate(ids):
        assert 8<=j<WIDTH
        k=perm[j]
        here=trace[j]*powers[t-changed[j]]
        local.append(here)
        other.append(trace[k]*powers[t-changed[k]])
        trace[j]=1.+DECAY*here
        changed[j]=t+1
    x=np.asarray(local)
    shadow=np.asarray(other)
    values=np.stack((x-64*rates[ids],x,shadow-64*rates[np.asarray(perm,dtype=int)[ids]]),-1)
    strength=np.clip((values-1.)*.5,0,1)
    strength[:PREFIX]=0
    return strength


def onsets(story,units):
    raw=[units[x] for x in story["ids"]]
    blob=b"".join(raw)
    assert blob.decode("utf8",errors="replace")==story["text"]
    words=list(re.finditer(rb"[A-Za-z]+(?:'[A-Za-z]+)?",blob))
    pos=np.searchsorted(np.cumsum([len(x) for x in raw]),[m.start() for m in words],side="right")
    return pos,[m[0].decode("ascii").lower().removesuffix("'s") for m in words]


def trials(story,rates,units,name,item,job):
    # The trace finishes before the examiner accesses the text, chosen identity or request.
    s=potentials(story["ids"],rates)
    positions,words=onsets(story,units)
    eligible=positions>=PREFIX
    array=np.asarray(words,dtype=str)
    masks=(array==name.casefold(),array!=name.casefold(),array==item,array==job)
    assert len(s)==len(story["ids"])
    result={}
    for flag,mask in zip(TERMS,masks,strict=True):
        starts=positions[mask & eligible]
        result[flag+"_all"]=int(mask.sum())
        result[flag]=len(starts)
        for arm,v in zip(ARMS,s[starts].T,strict=True):
            result[flag+"_"+arm]=int((v>0).sum())
            result[flag+"_"+arm+"_micro"]=int(round(1e6*v.sum()))
    return result


def summary(items):
    cols=tuple(k for k in items[0] if k.split("_")[0] in TERMS) if items else ()
    z={k:sum(b[k] for b in items) for k in cols}
    out=dict(starts=len(items))
    for k in TERMS:
        out[k+"_all"]=z.get(k+"_all",0)
        out[k]=z.get(k,0)
        for a in ARMS:
            col=k+"_"+a
            out[col]=z.get(col,0)
            out[col+"_micro"]=z.get(col+"_micro",0)
    m,n=out["own"],out["other"]
    for a in ARMS:
        out["gap_"+a]=out["own_"+a]*n-out["other_"+a]*m
    out["denominator"]=m*n
    out["enough"]=int(len(items)>=5 and m>=100 and n>0)
    out["passes"]=int(out["enough"] and 5*out["own_prior"]>=2*m and 4*out["other_prior"]<=n
              and 20*(out["gap_prior"]-out["gap_shuffled"])>=3*m*n and out["gap_prior"]>out["gap_flat"])
    return out
