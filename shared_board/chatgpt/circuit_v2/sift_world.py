"""An out-of-practice panel with identical prefixes inside every block."""
import random
import torch
from torch.nn import functional as F
import defer_world as d
import thread_world as w


SEED=21430099
EXTRA=(
  ("keep_this",True," Keep this."),
  ("cancel_this",False," Cancel this."),
  ("save_it",True," Save it."),
  ("ignore_now",False," Ignore it now."),
  ("yes_confirm",True," Yes, confirm it."),
  ("no_withdraw",False," No, I take that back."),
  ("confirm_all",True," I confirm that."),
  ("ignore_all",False," Ignore all of that."),
  ("last_keep",True," Cancel it. No, keep it."),
  ("last_cancel",False," Keep it. No, cancel it."),
  ("true",True," This is true."),
  ("fiction",False," This is fiction."))


def hard():
    rng=random.Random(SEED)
    groups=w.held()
    base={(role,size):names for role,size,names in groups}
    for role,size,names in groups:
        form=rng.randrange(2)
        lead=rng.choice(("No, ",""))
        references=[]
        for which in w.ROLES:
            q=base[which,size]
            cut=rng.randint(1,len(q)-1)
            values=q[cut:]+q[:cut]
            references.append(d.contact(values))
            if role==which:
                old=values
        bank=torch.stack(references,1)
        revised=bank.clone()
        revised[:,w.ROLES.index(role)]=d.contact(names)
        text=[]
        targets=[]
        details=[]
        for label,positive,extra in EXTRA:
            msgs=d.phrases(d.Line(label,positive,extra,lead),role,form,names)
            text.extend("Q: "+v+"\n" for v in msgs)
            targets.append(revised if positive else bank)
            details.extend(dict(role=role,size=size,index=i,form=form,case=label,
                 desired=positive,old=a,new=b,wording=m)
                 for i,(a,b,m) in enumerate(zip(old,names,msgs,strict=True)))
        pieces=d.encode(text)
        lengths=torch.tensor(list(map(len,pieces)))
        width=int(lengths.max())
        lamps=torch.stack([F.pad(x,(width-len(x),0)) for x in pieces])
        mask=torch.arange(width)[None]>=width-lengths[:,None]
        assert not lamps[:,-1].any() and mask[:,-1].all()
        yield dict(role=role,size=size,lamp=lamps,valid=mask,old=bank.repeat(len(EXTRA),1,1,1),
                   target=torch.cat(targets),rows=details)
