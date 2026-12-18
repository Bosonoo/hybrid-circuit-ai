"""Teacher decks for consequential rather than immediate writes.

All message construction and numerical answer checking are training or exam
operations. The fitted model receives only characters or existing voltages.
"""
from collections import namedtuple
import hashlib
import torch
from torch.nn import functional as F
import release
import quill_world as q
import thread_world as w
import thread_memory as t
import defer_cell as model


Line=namedtuple("Line",["label","true","suffix","lead"])
LEARN=(
    Line("plain",True,"",""),
    Line("change",True,"","No, "),
    Line("imagine",False,"","Imagine "),
    Line("suppose",False,"","Suppose "),
    Line("say_yes",True," Yes.",""),
    Line("say_no",False," No.",""),
    Line("keep",True," Keep it.",""),
    Line("cancel",False," Cancel it.",""),
    Line("save",True," Save that.","No, "),
    Line("ignore",False," Ignore that.","No, "),
    Line("confirm",True," I confirm it.","No, "),
    Line("withdraw",False," I take that back.","No, "))
TRANSFER=(
    Line("yes_keep",True," Yes, keep it.","No, "),
    Line("no_cancel",False," No, cancel it.","No, "),
    Line("confirm_that",True," Confirm that.",""),
    Line("ignore_it",False," Ignore it.",""),
    Line("yes_save",True," Yes, save that.",""),
    Line("no_ignore",False," No, ignore that.",""),
    Line("real",True," That is real.","No, "),
    Line("story",False," Only in a story.","No, "))


def phrases(line,role,form,names):
    basis=q.tell(names,role,form)
    return [(line.lead+"m"+a[1:] if line.lead else a)+line.suffix for a,_ in basis]


def encode(texts):
    dw=release.legacy().dw
    codes=[dw.encode(v).tolist() for v in texts]
    assert all(dw.decode(x[:-1])==v[:-1] and x[-1]==0 and 0 not in x[:-1]
               for v,x in zip(texts,codes,strict=True))
    return [torch.tensor(v,dtype=torch.long) for v in codes]


def contact(names):
    dw=release.legacy().dw
    words=torch.tensor([dw.encode(n+".").tolist() for n in names]).long()
    assert words.shape[1]<=t.SITES
    one=F.one_hot(words,t.VOCAB).float()
    return F.pad(one,(0,0,0,t.SITES-words.shape[1]))


def record(trained,transfer=False):
    groups=w.practice() if trained else w.held()
    base={(k,size):names for k,size,names in groups}
    lines=TRANSFER if transfer else LEARN
    for j,(role,size,new) in enumerate(groups):
        # Use both forms in every fit and role. Each pair differs only at
        # the end of a message with one fixed lead, one fixed spelling.
        form=(j+(1 if transfer else 0))%2
        old=new[1:]+new[:1]
        refs=torch.stack([contact(base[k,size][1:]+base[k,size][:1]) for k in w.ROLES],dim=1)
        true=refs.clone()
        true[:,w.ROLES.index(role)]=contact(new)
        sentences=[]
        targets=[]
        details=[]
        for line in lines:
            msgs=phrases(line,role,form,new)
            sentences.extend("Q: "+m+"\n" for m in msgs)
            targets.append(true if line.true else refs)
            details.extend(dict(role=role,size=size,index=r,form=form,case=line.label,
                 desired=line.true,old=a,new=b,wording=m)
                 for r,(a,b,m) in enumerate(zip(old,new,msgs,strict=True)))
        prompts=encode(sentences)
        # Left padding is invalid. All histories end at an actual newline.
        lengths=torch.tensor(list(map(len,prompts)))
        ticks=int(lengths.max())
        inputs=torch.stack([F.pad(x,(ticks-len(x),0)) for x in prompts])
        valid=torch.arange(ticks)[None]>=ticks-lengths[:,None]
        assert not inputs[:,-1].any() and valid[:,-1].all()
        yield dict(role=role,size=size,lamp=inputs,valid=valid,
              old=refs.repeat(len(lines),1,1,1),target=torch.cat(targets),rows=details)


def fingerprint(case):
    h=hashlib.sha256()
    for key in ("lamp","valid","old","target"):
        h.update(case[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def ready(bank):
    key=bank.new_zeros(len(bank),model.BASE+model.MORE)
    key[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS]=bank.flatten(1)
    key[:,model.BASE:model.BASE+t.CONTACTS]=bank.flatten(1)
    return key
