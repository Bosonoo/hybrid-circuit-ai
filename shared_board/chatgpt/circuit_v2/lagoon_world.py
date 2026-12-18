"""Simulated colour lessons. This module is never imported by a policy."""
import numpy as np
import torch

import alias_school
from alias_visits import Swatch
import gamut_world as pigments
import mini_windows as ui
import pause_school
import pause_world
import two_school
import word_world


SPLITS={"check":(15811653,),"dev":(15831661,15851673),"fresh":(15871679,15891683)}
UNSEEN=np.array([[0,136,155],[144,176,42]],dtype=np.uint8)
COUNT=34
INSPECT=(0,1,2,3,10,18,26,34,35)
assert np.linalg.norm(UNSEEN[:,None].astype(float)-pigments.SWATCH[None,:,:],axis=2).min()>28.1


def size(origin):
    return 4 if origin in SPLITS["check"] else 16


def course(origin):
    n=size(origin)
    rng=np.random.default_rng(origin+407)
    extra=alias_school.invented(origin+191,n*(COUNT+1),"stress")
    first=alias_school.invented(origin+121,n,"fresh" if origin in SPLITS["fresh"] else "dev")
    if origin in (SPLITS["check"][0],SPLITS["dev"][0]):
        first[0]="lagoon"
    names=[first]+[extra[i*n:(i+1)*n] for i in range(COUNT-1)]
    assert len({word for row in names for word in row})==n*COUNT
    sequence=rng.permutation(n)%2
    index=int(np.argmin(sequence))
    sequence[0],sequence[index]=sequence[index],sequence[0]
    assert int(sequence[0])==0 and 2*int(sequence.sum())==n
    other=rng.integers(0,10,(COUNT-1,n))
    tail=pigments.SWATCH[other]
    # Within each visible pair all pages except the initial teaching,
    # the correction and the rejected old sample match exactly.
    order=np.concatenate((sequence,1-sequence))
    rgb=np.concatenate((UNSEEN[order][None],np.tile(tail,(1,2,1))))
    return dict(names=[r+r for r in names],colours=rgb,assignment=order,
                old=UNSEEN[1-order],unknown=extra[-n:]*2)


def lessons(origin,doc):
    rng=np.random.default_rng(origin+1087)
    for t,k in enumerate([0,1,0]+list(range(2,COUNT))+[0]):
        sample=doc["old"] if t in (0,35) else doc["colours"][k]
        prefix="initial" if t==0 else "other" if t==1 else "correction" if t==2 else (
               "foreign" if t==35 else "competitor")
        forms=alias_school.REWORD if t==2 else alias_school.SHOW
        words=doc["names"][k]
        text=[rng.choice(forms).format(w) for w in words[:len(words)//2]]*2
        assert max(map(len,text))<=47
        yield t,prefix,origin+2027*(t+1),text,sample


def card(pad,lines,light,seed,foreign):
    page=word_world.sheet(pad,lines,seed)
    if foreign:
        frame=page.frame.clone()
        frame[:,:8,:8]=page.background[:,None,None]
        page=page._replace(frame=frame,focus=torch.zeros_like(page.focus))
    assert torch.equal(*page.frame.chunk(2))
    spectrum=torch.as_tensor(light,device=page.frame.device,dtype=torch.float32)/255.
    return Swatch(*page,spectrum)


def stories(origin,doc,mode="main"):
    n=size(origin)
    source=pause_world.stories(origin)[:n]
    new=origin in SPLITS["fresh"]
    result=[]
    for j in range(2*n):
        i=j%n
        r=dict(source[i])
        alt,b=r["alt"],r["b"]
        if not new and i==0:
            # Teach the literal example in an engineering/development layout.
            alt,b=0,3
            rng=np.random.default_rng(origin+4041)
            r["mix"]=rng.permutation([0,1,2,3]).tolist()
        option=sorted(set(r["mix"])-{alt,b})
        which=int(doc["assignment"][j])
        use=1-which if mode=="swap" else which
        a=option[use]
        k=(-alt)%4
        forms=two_school.NEW if new else two_school.FORM
        f=two_school.NEG[i%4] if mode=="denied" else forms[i%len(forms)]
        word=doc["unknown"][j] if mode=="untaught" else doc["names"][0][j]
        request=two_school.prompt(f,k,k,word,two_school.PIGMENTS[b])
        asks=pause_school.NOVEL if new else pause_school.ASK
        yes=pause_school.ALTYES if new else pause_school.YES
        no=pause_school.ALTKEEP if new else pause_school.KEEP
        responses=[yes[i%len(yes)],no[i%len(no)],r["responses"][2],
                   yes[i%len(yes)] if r["foreign"] else r["responses"][3]]
        r.update(a=a,b=b,alt=alt,pair=i,request=request,option=option,which=use,
                 ask=pause_school.line(asks[i%len(asks)],alt,k),responses=responses,
                 clarify=pause_school.answer(0,alt),parts=list(two_school.profile(k,k)))
        result.append(r)
    for a,b in zip(result[:n],result[n:],strict=True):
        assert a["request"]==b["request"] and a["ask"]==b["ask"] and a["a"]!=b["a"]
        assert a["mix"]==b["mix"] and a["option"]==b["option"] and a["responses"]==b["responses"]
    return result


def desktop(rows,origin,device):
    n=len(rows)//2
    # Build once per distinct layout. The policy sees the same physical
    # colour samples under both meanings and under the memory exchange.
    board=pause_world.desktop(rows[:n],origin,"cpu")
    for i,r in enumerate(rows[:n]):
        for k,code in enumerate(r["option"]):
            ix=board.identity[i,ui.WELLS].tolist().index(code)
            paint=torch.tensor(UNSEEN[k],dtype=board.paint.dtype)
            board.paint[i,ix]=paint
            for area,xy in ((ui.WELLS,board.locations[i,ui.WELLS,ix]),(ui.SHEET,board.ribbon[i,ix])):
                x,y=xy.long().tolist()
                board.frames[i,area,:,y-3:y+4,x-3:x+4]=paint[:,None,None]
    assert len(board.frames.flatten(1).unique(dim=0))==n
    return type(board)(*(torch.cat((x,x),0).to(device) for x in board))


def colours(rows):
    return np.stack([np.stack([UNSEEN[r["which"]],pigments.SWATCH[r["b"]]]) for r in rows])
