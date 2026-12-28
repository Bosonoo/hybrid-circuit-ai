"""FULLSPAN. Cross the frozen additional read with the four fixed storage lessons."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fullspan_fit as fit
import staystitch_fit as first
import bridle_run as prior
from fullspan_fit import m,torch,B,c,F,ARMS,guard,sha,save,read,digest,pin
from bridle_run import Current,exam,rows
from twinlamp_run import grades
from pivot_run import parity

DECK=prior.fit.DECK
EVAL=tuple(p+"_"+q for p in ("full",*ARMS)for q in ("native","quick"))


def code():
    return {**fit.code(),**prior.code(),"fullspan_run":sha(Path(__file__))}


def packet(h,i,a,k):
    assert a in EVAL and k in ("exam","repeat")
    folder=fit.folder(h,i,"store").parent
    return folder/(a+str(i)+"_"+k+".json")


@torch.no_grad()
def single(home,i,a,model,y,pool,tokens,labels,parent,reverse,reader):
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
        outcome={name:v for name,v in grades(x,observed,visible,mask,take).items()if "_"not in name}
        for b in range(len(x)):
            panel,group,prompt,_,_=exam()[j+b]
            data=dict(seed=i,arm=a,index=j+b,panel=panel,group=group,
                      case=pin(prompt),state=digest(live[b]),memory=digest(bank[b]),
                      write=digest(g[b]),hold=digest(r[b]),**{name:v[b]for name,v in outcome.items()})
            if j+b<len(parent):
                for key in (tuple(data)if a=="full_quick"else ("memory","write","hold","case","length","read0","read1","first","second","mass","total")):
                    if key=="arm":continue
                    assert parent[j+b][key]==data[key],(j+b,key)
            paths[j+b]=data
    integrated=a.endswith("_quick")
    assert digest((model.cell if integrated else model).state_dict())==y["history"][-1]["net"]
    if integrated:assert digest(model.add.state_dict())==reader
    doc=dict(seed=i,arm=a,deck=DECK,reader=reader if integrated else "off",course=pin(y["cfg"]),read=y["mark"]["hash"],scripts=code(),
             ticks=ticks,delta=round(delta*1.e9),data=[paths[k]for k in range(len(tokens))])
    if reverse:assert doc==read(packet(home,i,a,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,a,phase)
    stamp=pin(doc)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("FULLSPAN",i,a,phase,len(paths),stamp[:12],round(ns/1.e9,3),doc["delta"],flush=True)


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    lex,pool,profile=fit.surface(h,out,i)
    assert pin(exam())==DECK
    (tokens,roles),_=fit.pack(lex,[v[2:]for v in exam()])
    _,_,origin=first.load(h,i,"full",profile)
    source,=[r for r in rows("fits","staystitch")if r["seed"]==i and r["arm"]=="full"]
    assert origin["mark"]["hash"]==source["final"]
    meta=dict(**profile,body=source["last"],origin=source["final"])
    reader,_,status=prior.restore(h,i,"quick_true",meta)
    extra,=[q for q in rows("fits","bridle")if q["arm"]=="quick_true"and q["seed"]==i]
    assert digest(reader.state_dict())==extra["last"]and status["mark"]["hash"]==extra["final"]
    quick=[t for t in rows("items","bridle")if t["arm"]=="quick_true"and t["seed"]==i]
    base=[t for t in rows("items","staystitch")if t["arm"]=="full"and t["seed"]==i]
    assert len(quick)==len(exam())and len(base)==len(c.deck())
    reverse=phase=="repeat"
    for a in (EVAL[::-1]if reverse else EVAL):
        arm,mode=a.split("_")
        cell,_,y=(first if arm=="full"else fit).load(h,i,arm,profile)
        model=Current(cell,reader).eval()if mode=="quick"else cell
        parent=quick if a=="full_quick"else base if a=="full_native"else ()
        single(h,i,a,model,y,pool,tokens,roles,parent,reverse,extra["last"])
        guard(h,start)
    assert digest(pool)==profile["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
