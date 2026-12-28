"""BRIDLE. Recompute all states without targets. Match against frozen parent receipts."""
import time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridle_fit as fit
from bridle_fit import (m,torch,B,c,F,DECK,ARMS,exam,guard,rows,sha,save,read,
                       digest,pin,Current)
from twinlamp_run import grades
from pivot_run import parity
from collections import OrderedDict


def restore(h,i,a,source):
    p=fit.folder(h,i,a)
    x,y=[read(p/(part+".json"))for part in ("pre","fit")]
    cfg=y["cfg"]
    assert x["cfg"]==cfg and cfg["files"]==fit.code()and cfg["input"]==source
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==fit.DECK
    assert pin(fit.course(i,"weave"))==cfg["course"]
    assert x["history"]==y["history"][:110]and len(y["history"])==fit.STEPS
    early=fit.reload(p,cfg,x)
    assert early["step"]==100
    end=fit.reload(p,cfg,y)
    assert end["step"]==fit.STEPS
    # grover_run.digest includes the mapping class. state_dict uses OrderedDict.
    weights=OrderedDict((k.removeprefix("reader."),t) for k,t in end["net"].items()if k.startswith("reader."))
    assert len(weights)==4 and digest(weights)==digest(OrderedDict((k[7:],v)for k,v in early["net"].items()if k.startswith("reader.")))
    assert digest(weights)==cfg["paired"]
    add,_=fit.init(i,a,weights)
    assert digest(add.state_dict())==cfg["first"]
    add.load_state_dict(end["net"])
    return add.requires_grad_(False).eval(),x,y


def code():
    return {**fit.code(),"bridle_run":sha(Path(__file__)),**{t:sha(Path(__file__).with_name(t+".py"))
                    for t in ("twinlamp_run","spotlight_run","pivot_run")}}


def packet(h,i,a,k):
    assert a in ARMS and k in ("exam","repeat")
    return fit.folder(h,i,a)/(k+".json")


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
            assert delta<4.e-6,delta
        live,bank,g,r,d=observed
        z=model.add.activity(x,visible,model.add.initial(len(x))[:,-1:].contiguous(),torch.zeros_like(visible))
        level=(2.*torch.sigmoid(z[:,-1,0]+model.add.bias)).clamp_max(1.)
        outcome={name:v for name,v in grades(x,observed,visible,mask,take).items()if "_"not in name}
        for b in range(len(x)):
            panel,group,prompt,_,_=exam()[j+b]
            data=dict(seed=i,arm=a,index=j+b,panel=panel,group=group,
                      case=pin(prompt),state=digest(live[b]),admit=round(float(level[b])*1.e6),memory=digest(bank[b]),
                      write=digest(g[b]),hold=digest(r[b]),**{name:v[b]for name,v in outcome.items()})
            if j+b<len(parent):
                for key in ("memory","write","hold","case","length"):
                    assert parent[j+b][key]==data[key],(j+b,key)
            paths[j+b]=data
    assert digest(model.add.state_dict())==y["history"][-1]["net"]
    doc=dict(seed=i,arm=a,deck=DECK,course=pin(y["cfg"]),read=y["mark"]["hash"],scripts=code(),
             ticks=ticks,delta=round(delta*1.e9),data=[paths[k]for k in range(len(tokens))])
    if reverse:assert doc==read(packet(home,i,a,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,a,phase)
    stamp=pin(doc)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("BRIDLE",i,a,phase,len(paths),stamp[:12],round(ns/1.e9,3),doc["delta"],flush=True)


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    cell,lex,pool,profile=fit.parent(h,out,i)
    assert pin(exam())==DECK
    (tokens,roles),_=fit.pack(lex,[v[2:]for v in exam()])
    parent=[t for t in rows("items","hasp")if t["arm"]=="bind_paired" and t["seed"]==i]
    assert len(parent)==len(exam())
    reverse=phase=="repeat"
    for a in (ARMS[::-1]if reverse else ARMS):
        add,_,y=restore(h,i,a,profile)
        model=Current(cell,add).eval()
        single(h,i,a,model,y,pool,tokens,roles,parent,reverse)
        assert digest(cell.state_dict())==profile["body"]
        guard(h,start)
    assert digest(pool)==profile["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
