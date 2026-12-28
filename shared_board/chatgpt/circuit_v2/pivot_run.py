"""PIVOT. Recompute all states without targets. Match against frozen parent receipts."""
import time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pivot_fit as fit
from pivot_fit import (m,torch,B,c,F,DECK,ARMS,exam,guard,rows,sha,save,read,
                       digest,pin,Current)
from twinlamp_run import grades


def code():
    return {**fit.code(),"pivot_run":sha(Path(__file__)),**{t:sha(Path(__file__).with_name(t+".py"))
                    for t in ("twinlamp_run","spotlight_run")}}


def packet(h,i,a,k):
    assert a in ARMS and k in ("exam","repeat")
    return fit.folder(h,i,a)/(k+".json")


def parity(cell,x,live,observed):
    rec=cell.initial(2)
    for j in range(live.size(1)):
        take=live[:2,j:j+1]
        out,rec,_,_,d=cell(x[:2,j:j+1],take,torch.zeros_like(take),rec,"split")
    errs=[(u-v[:2]).abs().max() for u,v in zip((out[:,0],rec[1],d[:,0]),
                           (observed[0],observed[1],observed[-1]),strict=True)]
    return max(float(e) for e in errs)


@torch.no_grad()
def single(home,i,a,model,y,pool,tokens,labels,parent,reverse):
    start=time.monotonic()
    paths={}
    ordered=[]
    cuts=(0,len(c.deck()),len(exam()))
    for left,right in zip(cuts,cuts[1:]):
        ordered.extend((t,min(t+B,right)) for t in range(left,right,B))
    ticks=ns=0
    delta=0.
    for j,k in (ordered[::-1]if reverse else ordered):
        ids=tokens[j:k]
        x=F.embedding(ids,pool)
        visible=ids.ge(8)
        t=time.perf_counter_ns()
        observed=m.inspect(model,x,visible,"split")
        ns+=time.perf_counter_ns()-t
        ticks+=int(visible.sum())
        mask=labels[j:k]
        take=torch.arange(len(x))
        if j%256==0 or j==len(c.deck()):
            # Scramble the examiner's tags. Nothing the model reads changes.
            grades(x,observed,visible,mask.roll(1,1),take)
            assert all(torch.equal(u,v)for u,v in zip(observed,m.inspect(model,x,visible,"split"),strict=True))
            delta=max(delta,parity(model,x,visible,observed))
            assert delta<2.e-6,delta
        live,bank,g,r,d=observed
        outcome={name:v for name,v in grades(x,observed,visible,mask,take).items()if "_"not in name}
        for b in range(len(x)):
            panel,group,prompt,_,_=exam()[j+b]
            data=dict(seed=i,arm=a,index=j+b,panel=panel,group=group,
                      case=pin(prompt),state=digest(live[b]),memory=digest(bank[b]),
                      write=digest(g[b]),hold=digest(r[b]),**{name:v[b]for name,v in outcome.items()})
            if j+b<len(parent):
                for key in ("memory","write","hold","case","length"):
                    assert parent[j+b][key]==data[key],(j+b,key)
            paths[j+b]=data
    assert digest(model.read.add.state_dict())==y["history"][-1]["net"]
    doc=dict(seed=i,arm=a,deck=DECK,course=pin(y["cfg"]),read=y["mark"]["hash"],scripts=code(),
             ticks=ticks,delta=round(delta*1.e9),data=[paths[k]for k in range(len(tokens))])
    if reverse:assert doc==read(packet(home,i,a,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,a,phase)
    stamp=pin(doc)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("PIVOT",i,a,phase,len(paths),stamp[:12],round(ns/1.e9,3),doc["delta"],flush=True)


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    cell,lex,pool,profile=fit.parent(h,out,i)
    plain=cell.read
    assert pin(exam())==DECK
    (tokens,roles),_=fit.pack(lex,[v[2:]for v in exam()])
    parent=[t for t in rows("items","staystitch")if t["arm"]=="full" and t["seed"]==i]
    assert len(parent)==len(c.deck())
    reverse=phase=="repeat"
    for a in (ARMS[::-1]if reverse else ARMS):
        add,_,y=fit.load(h,i,a,profile)
        try:
            cell.read=Current(plain,add).eval()
            single(h,i,a,cell,y,pool,tokens,roles,parent,reverse)
        finally:
            cell.read=plain
        assert digest(cell.state_dict())==profile["body"]
        guard(h,start)
    assert digest(pool)==profile["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
