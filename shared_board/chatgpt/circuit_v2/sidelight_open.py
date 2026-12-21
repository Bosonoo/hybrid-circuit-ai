"""SIDELIGHT. Same language transition, with one optional visual contact during output."""
from hashlib import sha256
import re
import numpy as np
import torch
from book_reply import where
from inset_cell import Pins,Sheet,sheets,ascii_light,ROWS,FEATURE
from marginalia_cell import Select,GAIN
from marginaliar_release import Release
from marginalia_run import library
from sidelight_cell import signals,strength,projection
from midstream_run import N,TEMP,LIMIT,NEXT,fingerprint,signature
from refrain_run import decode_batch

PROBES=("denied","blank","own","bare","twin")


class Spaced(Pins):
    """Same keys and all words in the same places. The spelling receives an initial space."""
    def encode(self,raw):
        sheet=super().encode(raw)
        changed=sheet.pieces.clone()
        for j,m in enumerate(re.finditer(rb"[A-Za-z]+",(raw+32).astype(np.uint8).tobytes())):
            if j>=len(changed):
                break
            a,e=m.span()
            parts=self.lexeme(np.concatenate((np.zeros(1,dtype=raw.dtype),raw[a:e])))
            chosen=(parts+[3])[:len(changed[j])]
            changed[j].zero_()
            changed[j,:len(chosen)]=torch.tensor(chosen)
        return Sheet(sheet.x,changed)


def pair(old):
    new=Spaced(old.reader.net.embedding.weight,old.port)
    return [Select(old.reader,old.port,p,Release(old.field),old.polarity) for p in (new,old.pins)]


def cue_view(writer,questions):
    return sheets([writer.pins.encode(ascii_light(x)) for x in questions]).x


class Vision:
    """The only interface from the virtual document to the returning currents is a rendered view."""
    def __init__(self,light,bank):
        self.light=light
        self.bank=bank
        self.memo={}
        self.log=[]

    def sample(self,document,j):
        raw=library.excerpt(document,"own",j)
        idx=(j,raw)
        if idx not in self.memo:
            seen=library.observation(self.light,self.bank,j,raw)
            ok=seen is not None
            if not ok:
                seen=np.empty(0,dtype=np.int16)
            rec=dict(visible=signature(raw),ok=int(ok),length=len(seen),
                   correct=int(ok and seen.tolist()==[ord(z)-32 for z in raw]),
                   sensed=sha256(seen.tobytes()).hexdigest())
            self.memo[idx]=(seen,rec)
        a,v=self.memo[idx]
        self.log.append(dict(j=j,**v))
        return a


def request(ordinary,used,live,weights,mask,pins):
    x,_=signals(ordinary,mask,pins)
    v=strength(x,weights["w"])
    admit=live & used.flatten().eq(0) & v.gt(weights["threshold"])
    return x,v,admit


def let_in(writer,scores,s,cue,want,view):
    """Apply a new charge only where contact was requested. Preserve any other spelling in progress."""
    alt,body=writer.admit((scores,s[:-1],cue),want,view)
    result=where(want,body,s)
    logits=torch.where(want[:,None],alt,scores)
    return logits,result


def step_choice(logits,mask,u):
    p=(logits.float().masked_fill(~mask,-torch.inf).double()/TEMP).softmax(-1).cumsum(-1)
    ids=(p<=u[:,None]).long().sum(-1)
    assert mask[ids].all()
    return ids,~mask[logits.argmax(-1)]


def recorded(doc,ids,reader,j):
    """The simulator's document contains the old submission and the bytes typed so far."""
    old="" if doc is None else doc[j]["text"]+"\n"
    return old+reader.decode(ids)


def shadow(book,k,reader):
    # Equal time. None of a neighbour's later text may be rendered.
    old="" if "opening" not in book else book["opening"]["text"]+"\n"
    return old+reader.decode(book["story"]["ids"][:k])


def write(writer,vision,prep,weights,cue,opening,sample):
    """One document in simulation. No previous run, counterpart, next word or answer key."""
    mask=writer.port.mask
    y,s,live=prep
    n=len(y)
    assert n==N
    pins=projection(writer.reader,mask)
    doc=[[] for _ in range(n)]
    errors=[0]*n
    taps=[None]*n
    # Cue is retained once as a numerical field in this state. The receipt is initially uncharged.
    state=writer.start(s)+((cue.flatten(1),y.new_zeros(n,1)),)
    before=(torch.zeros_like(y),tuple(tuple(torch.zeros_like(z) for z in group) for group in state))
    look=[]
    log=sha256()
    schedules=0
    for k,u in enumerate(sample):
        if not bool(live.any()):
            break
        light,receipt=state[-1]
        if k>0 and (live & receipt[:,0].eq(0)).any():
            x,v,act=request(y,receipt,live,weights,mask,pins)
            schedules+=int((live & receipt[:,0].eq(0)).sum())
            log.update(v.numpy().tobytes())
            log.update(act.numpy().tobytes())
            if act.any():
                assert not state[-2][0][act].ne(0.).any()
                before=(torch.where(act[:,None],y,before[0]),where(act,state,before[1]))
                def fetch(j):
                    assert bool(act[j]) and taps[j] is None and len(doc[j])==k
                    text=recorded(opening,doc[j],writer.reader,j)
                    a=vision.sample(text,j)
                    taps[j]=dict(step=k,pressure=float(v[j]),x=x[j].tolist(),image=vision.log[-1])
                    look.append(j)
                    return a
                y,b=let_in(writer,y,state[:-1],light.view(n,ROWS,FEATURE),act,fetch)
                state=b+((light,torch.maximum(receipt,act.float()[:,None])),)
        ids,bad=step_choice(y,mask,u)
        for j,num in enumerate(ids.tolist()):
            if not live[j]:
                continue
            errors[j]+=int(bad[j])
            if num!=3:
                doc[j].append(num)
        z,body=writer.net(ids[:,None],state[:-1])
        y=z[:,0]
        state=where(live,body+(state[-1],),state)
        live=live & ids.ne(3)
    assert sorted(look)==[j for j,q in enumerate(taps) if q is not None]
    story=[dict(ids=d,text=writer.decode(d),reason="limit" if alive else "end",blocked=e)
           for d,alive,e in zip(doc,live,errors,strict=True)]
    return story,state,taps,before,dict(decisions=schedules,trace=log.hexdigest(),
             reached=len(look),steps=k_len(story),state=fingerprint(state))


def k_len(story):
    return sum(len(x["ids"])+int(x["reason"]=="end") for x in story)


def probe(writers,eye,before,taps,random,books,twin,weights):
    """Align exact saved pre-contact rows. Exchange only characters available at that point."""
    y,s=before
    w=writers[0]
    live=torch.tensor([t is not None for t in taps])
    cue,receipt=s[-1]
    x,v,want=request(y,receipt,live,weights,w.port.mask,projection(w.reader,w.port.mask))
    assert torch.equal(want,live)
    signal=random.new_zeros(NEXT,N)
    original=[]
    mate=[]
    for j,t in enumerate(taps):
        original.append("")
        mate.append("")
        if t is not None:
            assert float(v[j])==t["pressure"] and x[j].tolist()==t["x"]
            k=t["step"]
            count=min(NEXT,LIMIT-k)
            signal[:,j]=random[:NEXT,j]
            signal[:count,j]=random[k:k+count,j]
            original[j]=shadow(books[j],k,w.reader)
            mate[j]=shadow(twin[j],k,w.reader)
    out={k:[None]*N for k in PROBES}
    sights={}
    if not live.any():
        return out,sights
    for mode in PROBES:
        calc=writers[int(mode=="bare")]
        begin=len(eye.log)
        def fetch(j):
            assert taps[j] is not None and mode!="denied"
            content=original[j] if mode in ("own","bare") else mate[j] if mode=="twin" else ""
            return eye.sample(content,j)
        act=want if mode!="denied" else torch.zeros_like(want)
        z,body=let_in(calc,y,s[:-1],cue.view(N,ROWS,FEATURE),act,fetch)
        sights[mode]=eye.log[begin:]
        assert len(sights[mode])==int(act.sum())
        if mode in ("blank","denied"):
            assert torch.equal(z,y)
        answers,_=decode_batch(calc,(z,body),w.port.mask,signal,NEXT,False)
        for j,t in enumerate(taps):
            if t is None:
                continue
            k=t["step"]
            rec=answers[j]
            n=min(NEXT,LIMIT-k)
            q=rec["ids"][:n]
            out[mode][j]=dict(ids=q,end=int(rec["reason"]=="end" and len(q)<n),text=w.decode(q))
    assert out["denied"]==out["blank"]
    return out,sights
