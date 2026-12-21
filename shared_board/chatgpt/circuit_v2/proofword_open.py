"""PROOFWORD. Read only after the current proposal, before any output or advance."""
from hashlib import sha256
import torch
from book_reply import where
from sidelight_open import (N,NEXT,LIMIT,ROWS,FEATURE,GAIN,PROBES,Vision,pair,cue_view,
    let_in,step_choice,recorded,shadow,fingerprint,decode_batch,k_len)
from proofword_cell import pins as projection,activity
from sidelight_cell import strength


def request(ordinary,used,live,weights,mask,pins,previous,noise):
    options,candidate=activity(ordinary,mask,pins,previous,noise)
    x=options[weights["arm"]]
    v=strength(x,weights["w"])
    admit=live & used.flatten().eq(0) & v.gt(weights["threshold"])
    return x,v,admit,candidate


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
            x,v,act,plan=request(y,receipt,live,weights,mask,pins,ids,u)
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
                    taps[j]=dict(step=k,proposed=int(plan[j]),pressure=float(v[j]),x=x[j].tolist(),image=vision.log[-1])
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


def probe(writers,eye,before,taps,random,books,twin,weights):
    """Align exact saved pre-contact rows. Exchange only characters available at that point."""
    y,s=before
    w=writers[0]
    live=torch.tensor([t is not None for t in taps])
    cue,receipt=s[-1]
    previous=torch.tensor([books[j]["story"]["ids"][t["step"]-1] if t else 3 for j,t in enumerate(taps)])
    u=random.new_tensor([float(random[t["step"],j]) if t else 0.5 for j,t in enumerate(taps)])
    x,v,want,plan=request(y,receipt,live,weights,w.port.mask,projection(w.reader,w.port.mask),previous,u)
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
            assert int(plan[j])==t["proposed"]==(books[j]["story"]["ids"]+[3])[k]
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
