"""New lessons and independent comparisons with unchanged six-role grammar."""
import random
import torch
from torch.nn import functional as F
import thread_world as w
import crosstalk as cross
import defer_world as d
import sift_world as old
import trail_memory


TRAIN=(
  ("was","It was real.","It was fiction."),
  ("fact","A real fact.","A made up story."),
  ("agreement","Yes, real.","No, fiction."),
  ("accuracy","It was true.","It was pretend."),
  ("report","A true fact.","A story."),
  ("truth","Yes, true.","No, pretend."),
  ("request","Please save that.","Please ignore that."),
  ("later","I now confirm it.","I now take that back."),
  ("reverse","No. Yes.","Yes. No."),
  ("kept","Cancel it. Keep it.","Keep it. Cancel it."),
  ("saved","Ignore that. Save that.","Save that. Ignore that."),
  ("confirm","Cancel it. I confirm it.","I confirm it. Cancel it."))
FRESH=(
  ("polite","Please keep it.","Please cancel it."),
  ("present","It is true.","It is a story."),
  ("past","This was real.","This was fiction."),
  ("change","No. Save that.","Yes. Ignore that."),
  ("order","Ignore it. Then keep it.","Keep it. Then ignore it."),
  ("unseen","Go ahead.","Just kidding."))
ORIGIN=21510131


def lines(pairs):
    return [(name+("_on" if positive else "_off"),positive," "+body)
            for name,yes,no in pairs for body,positive in ((yes,True),(no,False))]


def disjoint():
    given={line.suffix.strip().lower() for line in d.LEARN if line.suffix}
    first={line.suffix.strip().lower() for line in d.TRANSFER}
    hard={line.strip().lower() for _,_,line in old.EXTRA}
    new,extra=[{text.strip().lower() for _,_,text in lines(g)} for g in (TRAIN,FRESH)]
    combined=given|first|hard|new|extra
    assert len(combined)==8+8+12+24+12
    assert all(len(t)+1<=trail_memory.CELLS for t in combined)


def batches(learning):
    disjoint()
    rng=random.Random(ORIGIN)
    previous={x for _,_,names in w.practice()+w.held() for x in names}
    if learning:
        subjects=w.practice()
        # Blocks of eight additions keep memory use below the original test.
        groups=[lines(TRAIN)[j:j+8] for j in (0,8,16)]
    else:
        previous.update(x for g in cross.deck() for x in g["values"])
        subjects=list(w.examples(ORIGIN,w.LENGTHS,w.EXAM,sorted(previous)))
        names=[x for _,_,names in subjects for x in names]
        assert len(set(names)-previous)==240
        groups=[lines(FRESH)]
    base={(role,size):q for role,size,q in subjects}
    for j,(role,size,values) in enumerate(subjects):
        mode=(j%2) if learning else rng.randrange(2)
        lead=rng.choice(("No, ",""))
        original=[]
        for name in w.ROLES:
            q=base[name,size]
            step=1 if learning else rng.randrange(1,len(q))
            shifted=q[step:]+q[:step]
            original.append(d.contact(shifted))
            if role==name:
                old_names=shifted
        bank=torch.stack(original,1)
        new=bank.clone()
        new[:,w.ROLES.index(role)]=d.contact(values)
        for group in groups:
            text=[]
            expected=[]
            details=[]
            for label,yes,tail in group:
                messages=d.phrases(d.Line(label,yes,tail,lead),role,mode,values)
                text.extend("Q: "+m+"\n" for m in messages)
                expected.append(new if yes else bank)
                details.extend(dict(index=i,role=role,size=size,case=label,form=mode,desired=yes,old=a,new=b,wording=s)
                          for i,(a,b,s) in enumerate(zip(old_names,values,messages,strict=True)))
            pieces=d.encode(text)
            length=torch.tensor(list(map(len,pieces)))
            width=int(length.max())
            lamp=torch.stack([F.pad(x,(width-len(x),0)) for x in pieces])
            mask=torch.arange(width)[None]>=width-length[:,None]
            assert mask[:,-1].all() and not lamp[:,-1].any()
            yield dict(role=role,size=size,old=bank.repeat(len(group),1,1,1),target=torch.cat(expected),lamp=lamp,
                       valid=mask,rows=details)
