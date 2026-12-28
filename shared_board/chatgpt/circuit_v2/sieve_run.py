"""SIEVE. Relevance gate with pre-existing reads. No targets in the forward path."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sieve_fit as fit
from sieve_fit import (torch,F,B,DECK,Current,Select,m,exam,pin,TESTS,address,guard,save,read,digest,sha,pack)
from fullspan_run import parity,grades,c


def code():
    return {**fit.code(),"sieve_run":sha(Path(__file__))}


def packet(h,i,a,k):
    assert k in ("exam","repeat")
    return fit.folder(h,i,address(a))/(a+"_"+k+".json")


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
        chosen=(g*m.expanded(torch.ones_like(g),r)).sum(-1)
        strength=chosen.sum(-1)
        main=(chosen*mask.gt(0)).sum(-1)
        outcome={name:v for name,v in grades(x,observed,visible,mask,take).items()if "_"not in name}
        for b in range(len(x)):
            panel,group,prompt,_,_=exam()[j+b]
            data=dict(seed=i,arm=a,index=j+b,panel=panel,group=group,
                      case=pin(prompt),state=digest(live[b]),memory=digest(bank[b]),
                      write=digest(g[b]),hold=digest(r[b]),
                      stored=round(float(strength[b])*1.e6),inside=round(float(main[b])*1.e6),**{name:v[b]for name,v in outcome.items()})
            same=("hold",)if a.endswith("_enter")else ("write",)if a.endswith("_hold")else ()
            for key in ("case","length","read0","read1",*same):
                assert parent[j+b][key]==data[key],(j+b,key)
            paths[j+b]=data
    assert digest(model.cell.state_dict())==reader["storage"]
    assert digest(model.add.state_dict())==reader["extra"]
    assert digest(model.switch.state_dict())==y["history"][-1]["net"]
    doc=dict(seed=i,arm=a,deck=DECK,parent=reader["parent"],course=pin(y["cfg"]),read=y["mark"]["hash"],scripts=code(),
             ticks=ticks,delta=round(delta*1.e9),data=[paths[k]for k in range(len(tokens))])
    if reverse:assert doc==read(packet(home,i,a,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,a,phase)
    stamp=pin(doc)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("SIEVE",i,a,phase,len(paths),stamp[:12],round(ns/1.e9,3),doc["delta"],flush=True)


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    lex,pool,profile,bank,extra,receipts=fit.source(h,out,i)
    assert pin(exam())==DECK
    (tokens,roles),_=pack(lex,[v[2:]for v in exam()])
    rev=phase=="repeat"
    for a in (TESTS[::-1]if rev else TESTS):
        base,version=a.split("_")
        shift,_,fitted=fit.load(h,i,address(a),receipts[base])
        cell=Select(bank[base],extra,shift,version).eval()
        baseline=read(fit.fp.packet(h,i,base+"_quick","exam"))["proof"]["data"]
        assert len(baseline)==len(exam())
        single(h,i,a,cell,fitted,pool,tokens,roles,baseline,rev,receipts[base])
        guard(h,start)
    assert digest(pool)==profile["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
