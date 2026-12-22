"""FOLIOEDGE. Frozen display spelling contacts, without any writing or commander."""
from pathlib import Path
import sys
import hashlib
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import folioedge_cases as task
import pagecall_run as old
from pagecall_run import digest,keep,read
from sourcebook_exam import observe,body

CODE=(*old.CODE,"folioedge_cases","folioedge_run")
LOCK="71027f0b5aac8b368395ee8272e9acaf2ca20409f325efd9b28d98dfddaf7233"
WRITERS=("barebriefbase","onceballadlarge","bareequalres")


def inspect(net,batch):
    x,y=observe(batch)
    _,attend=net.sense(x)
    v=net.inspect(x,y)
    weights=attend[:,-1]
    assert torch.equal(v,torch.bmm(attend[:,body.ROWS:],y).squeeze(1))
    assert (v-torch.bmm(weights[:,None],y).squeeze(1)).abs().max()<=1e-6
    return [body.letters(r) for r in v.numpy()],weights.numpy()


def examine(net,panel):
    pairs=task.deck()
    entries=[(name,c) for a,b,c in pairs for name in (a,b)]
    cases=[task.frame(w,other,panel) for w,other in entries]
    out=[]
    for cap in task.CAPS:
        messages=[task.crop(s,cap) for s in cases]
        z,p=inspect(net,messages)
        position=panel[-1]*2
        correct=np.array([k==w[0] for k,w in zip(z,entries,strict=True)])
        rival=np.array([k==w[1] for k,w in zip(z,entries,strict=True)])
        first=np.array([body.symbols(s)[0]==k for k,s in zip(z,messages,strict=True)])
        fixed=np.array([body.symbols(s)[0]==w[0] for s,w in zip(messages,entries,strict=True)])
        share=p[:,position]
        best=p.argmax(1)
        dominated=share>.500001
        assert not (dominated&~correct).any()
        flags=np.stack((correct,rival,first,fixed,dominated,position==best),-1)
        count=(len(z),int(correct.sum()),int(correct.reshape(-1,2).all(1).sum()))
        out.append(dict(cap=cap,frame=panel[0],comma=panel[1],longer=panel[2],
           competitor=panel[3],displaced=panel[4],cases=count[0],correct=count[1],both=count[2],
           fixed=int(fixed.sum()),majority=int(dominated.sum()),top=int((position==best).sum()),
           follows_first=int(first.sum()),follows_rival=int(rival.sum()),
           mean=float(share.mean()),minimum=float(share.min()),median=float(np.median(share)),
           flags=np.packbits(flags).tobytes().hex(),winners=best.astype(np.uint8).tobytes().hex(),
           currents=hashlib.sha256(p.tobytes()).hexdigest()))
    return out


def decision(rows):
    result={}
    assert len(rows)==len(task.PANELS)*len(task.CAPS)
    for cap in task.CAPS:
        for moved in (0,1):
            who=[q for q in rows if q["cap"]==cap and q["displaced"]==moved]
            assert len(who)==16
            low=min(r["correct"] for r in who)
            high=max(r["correct"] for r in who)
            exchange=min(r["both"] for r in who)
            result["view%dpos%d"%(cap,moved)]=dict(correct=sum(x["correct"] for x in who),
                   n=len(who)*task.N*2,low=low,high=high,min_pairs=exchange,
                   passed=int(low*2>=task.N*3 and exchange*10>=task.N*9 and
                                (high-low)*10<=task.N))
    return result


def folder(h,i,k):
    return h/("v2folioedge"+k+str(i))


def config(h,i,k,load=read):
    p=old.folder(h,i,k)
    assert task.lock()==LOCK
    assert load(p/"restart.json")==old.receipt(p,load(p/"result.json"))
    cfg=load(p/"settings.json")
    assert cfg["lock"]==old.LOCK
    return dict(seed=i,kind=k,prior=digest(p/"restart.json"),weights=cfg["model"],lock=LOCK,
             files={w:digest(Path(__file__).with_name(w+".py")) for w in CODE},
             torch=str(torch.__version__),cases=task.N,base=task.BASE,caps=list(task.CAPS))


@torch.inference_mode()
def run(h,i,k,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("test","restart")
    old.old.configure()
    dest=folder(h,i,k)
    dest.mkdir(exist_ok=True)
    seal=keep(dest/"settings.json",config(h,i,k))
    was=stage=="restart"
    net=old.restore(h,i,k)
    data={j:examine(net,j) for j in reversed(task.PANELS) if was}
    if not was:
        data={j:examine(net,j) for j in task.PANELS}
    rows=[q for key in task.PANELS for q in data[key]]
    result=dict(config=seal,rows=rows,decision=decision(rows))
    if was:
        assert read(dest/"result.json")==result
    value=keep(dest/"result.json",result)
    if was:
        keep(dest/"restart.json",dict(result=value,rows=len(rows)))
    print(i,k,stage,*(q["correct"] for q in result["decision"].values()))

def old_folder(h,a,i):
    return h/("v2folioedgeauthor"+a+str(i))


def pages(h,a,i,load=read):
    from authorsdesk_cases import chosen
    p=h/("v2glanceback"+a+str(i))
    r=load(p/"result.json")
    assert load(p/"restart.json")["result"]==digest(p/"result.json")
    authors={}
    for j,d in ((0,0),(0,1),(1,0),(1,1)):
        key="visit%d_%d_intro"%(j,d)
        dat=load(p/(key+".json"))
        assert digest(p/(key+".json"))==r["receipts"][key]
        page=p/(key+".private")
        assert digest(page)==dat["body"]==dat["record"]["output"]
        t=page.read_bytes().decode("ascii")
        ok=dat["record"]["complete"] and dat["record"]["submitted"] and dat["record"]["opened"]==0
        w=chosen(j,t) if ok else ""
        authors[j,d]=(t.replace("\n"," ")[:288] if ok else "",w,int(bool(w and ok)),dat["body"])
    return authors


def condition(h,a,i,load=read):
    k="grurich" if a=="bareequalres" else "rich"
    assert a in WRITERS
    deck=folder(h,i,k)
    assert load(deck/"restart.json")["result"]==digest(deck/"result.json")
    p=h/("v2glanceback"+a+str(i))
    return dict(writer=a,seed=i,fit=k,lock=LOCK,source=digest(p/"restart.json"),
        base=digest(deck/"restart.json"),code=digest(Path(__file__)),torch=str(torch.__version__))


def changed(first,second):
    a=task.MATCH.search(first)
    b=task.MATCH.search(second)
    if a and b:
        return (a.group()+second[b.end():])[:288]
    return ""


def archived(net,authors,again):
    rows=[]
    for j,d in (reversed(authors) if again else authors):
        t,expected,valid,source=authors[j,d]
        adjacent=authors[j,1-d][0]
        for kind in ("same","context","punctuation"):
            view=t if kind=="same" else changed(t,adjacent)
            if kind=="punctuation":
                view=t
                first=task.MATCH.search(view)
                if first:
                    z=first.end()
                    view=(view[:z]+(view[z+1:] if view[z:z+1]=="," else ","+view[z:]))[:288]
            for cap in task.CAPS:
                text=task.crop(view,cap)
                x,p=inspect(net,[text])
                words=body.symbols(text)
                top=int(p[0].argmax())
                initial=words[0] if words else ""
                rows.append(dict(j=j,draw=d,control=kind,cap=cap,valid=valid,n=len(words),
                     correct=int(bool(valid and expected==x[0])),first=int(bool(words and x[0]==initial)),
                     fixed=int(bool(valid and initial==expected)),majority=int(p[0,0]>.500001),
                     weight=float(p[0,0]),winner=top,strength=float(p[0,top]),other=int(bool(x[0] in words[1:])),
                     comma=int(bool(words and text.startswith(initial+","))),
                     tape=source,reading=hashlib.sha256(p.tobytes()).hexdigest()))
    return sorted(rows,key=lambda x:(x["j"],x["draw"],x["control"],x["cap"]))


@torch.inference_mode()
def legacy(h,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("test","restart")
    old.old.configure()
    dest=old_folder(h,a,i)
    dest.mkdir(exist_ok=True)
    cfg=condition(h,a,i)
    seal=keep(dest/"settings.json",cfg)
    again=stage=="restart"
    net=old.restore(h,i,cfg["fit"])
    results=archived(net,pages(h,a,i),again)
    value=dict(config=seal,rows=results)
    if again:
        assert read(dest/"result.json")==value
    proof=keep(dest/"result.json",value)
    if again:
        keep(dest/"restart.json",dict(result=proof,rows=len(results)))
    print(a,i,stage,*(sum(r["correct"] for r in results if r["cap"]==c and r["control"]=="same") for c in task.CAPS))


if __name__=="__main__":
    h=Path(sys.argv[1])
    i=int(sys.argv[2])
    actor=sys.argv[3]
    stage=sys.argv[4]
    if actor in WRITERS:
        legacy(h,i,actor,stage)
    else:
        run(h,i,actor,stage)
