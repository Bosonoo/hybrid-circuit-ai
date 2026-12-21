"""SIDELIGHTR. Preserve the expected lexical embedding in the inspection contact."""
import torch
import sidelight_cell as old
import sidelight_lessons as task
from lampmark_rank import rank

COUNT=64
SALT=8017415
ARMS=("original","scramble","lexical")
SPLITS=("lesson","tune","blind","alternate")
OTHER=("After a short pause # spoke again.",
       "Under the old oak tree # saw a little fox.",
       "Many people were waiting for # at the station.",
       "All this left # feeling quite confused.")
ARRIVAL=("A visitor by the name of {b} hurried along the pavement.",
         "The tall stranger turned out to be {b}.",
         "Inside the house {b} was asleep by the fire.",
         "A neighbour of the baker, {b}, arrived bringing the {o}.")


def decks():
    data={k:task.lessons(k) for k in SPLITS[:-1]}
    table=[]
    for x in data["blind"]:
        j=x["subject"]
        _,o,n,b,_=next(r for r in task.CHALLENGE if r[0]==j)
        b=b if x["name"]==n else n
        def alter(s):
            for old_,new in zip(task.DECOY,ARRIVAL,strict=True):
                s=s.replace(old_.format(b=b,o=o),new.format(b=b,o=o))
            for old_,new in zip(task.HELD,OTHER,strict=True):
                s=s.replace(old_.split(" #")[0],new.split(" #")[0])
                s=s.replace(old_.split("#")[1],new.split("#")[1])
            return s
        row=dict(x,text=alter(x["text"]),prefix=alter(x["prefix"]))
        assert (row["text"]!=x["text"])==bool(x["target"] or x["distractor"])
        assert not x["target"] or row["text"].startswith(row["prefix"]+" "+x["name"])
        if x["distractor"]:
            assert any(a.format(b=b,o=o) in row["text"] for a in ARRIVAL)
        if x["target"]:
            assert any(a.replace("#",x["name"]) in row["text"] for a in OTHER)
        table.append(row)
    data["alternate"]=table
    return data


def pins(reader,mask):
    E=reader.net.embedding.weight.detach().double()
    assert E.shape[0]==4096 and E.shape[1]>=COUNT
    table=torch.nn.functional.normalize(E[:,:COUNT],dim=-1)
    valid=mask.nonzero().flatten()
    shuffled=table.clone()
    g=torch.Generator().manual_seed(SALT)
    shuffled[valid]=table[valid[torch.randperm(len(valid),generator=g)]]
    return old.projection(reader,mask),shuffled,table


def signals(logits,mask,rails,arm):
    x,p=old.signals(logits,mask,rails[0])
    if arm=="original":
        return x,p
    return torch.cat((x,p.matmul(rails[ARMS.index(arm)])),1),p


def readings(r,mask,rails,lessons):
    result={k:[] for k in ARMS}
    for j in range(0,len(lessons),6):
        group=lessons[j:j+6]
        ids=[task.encode(r,x) for x in group]
        span=max(len(t[0]) for t in ids)
        tokens=torch.tensor([v[0]+[3]*(span-len(v[0])) for v in ids])
        logits,_=r.net(tokens)
        assert logits.shape==(len(ids),span,4096)
        for rec,z,(seq,start,good,desired) in zip(group,logits,ids,strict=True):
            x,prob=old.signals(z[start:len(seq)],mask,rails[0])
            assert (good>=0)==bool(rec["target"])
            b=torch.zeros(len(x),dtype=torch.float64)
            if good>=0:
                b[good]=1.-prob[good,desired]
            for a,mat in zip(ARMS,rails,strict=True):
                inputs=x if a=="original" else torch.cat((x,prob.matmul(mat)),1)
                result[a].append((inputs,b,good))
    return result


def stats(data,w,v):
    t=old.schedule(data,w)
    summary=old.measure(t,v)
    d=rank([(p.numpy(),n) for p,y,n in t])
    details=[]
    for j,(p,y,n) in enumerate(t):
        selected=(p>v).nonzero().flatten()
        k=int(selected[0]) if len(selected) else -1
        details.append(dict(j=j,length=len(p),need=n,first=k,best=int(p.argmax()),peak=float(p.max()),
           strength=float(p[n]) if n>=0 else -1.,wrong=int(k>=0 and k!=n),
           hit=int(k>=0 and k==n),beats=int(n>=0 and (p[:n]>=p[n]).sum()==0)))
    assert sum(x["hit"] for x in details)==summary["hit"]
    assert sum(x["wrong"] for x in details)==summary["false"]
    assert sum(x["beats"] for x in details)==d["reachable"]
    return dict(**summary,**d),details


def headway(summary):
    gained=1
    passing=1
    out={}
    for s in SPLITS[2:]:
        a,b,c=[summary[k][s] for k in ARMS]
        out[s+"_gain"]=c["hit"]-max(a["hit"],b["hit"])
        out[s+"_added"]=c["false"]-min(a["false"],b["false"])
        passing*=c["gate"]
        gained*=int(out[s+"_gain"]>=4 and out[s+"_added"]<=0)
    return dict(**out,ready=passing,advantage=gained*passing)
