"""JOINERY. Recheck original panels and both sets of writing contacts after calibration. No targets in the forward path."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joinery_fit as fit
from joinery_fit import (torch,F,B,DECK,Current,m,exam,pin,ARMS,guard,save,read,digest,sha,pack)
from fullspan_run import parity,grades,c
from closeword_run import inputs
from vignette_cases import deck as stories,jobs,PANELS
from pivot_counts import strict
from twinlamp_run import tell,integer


def code():
    return {**fit.code(),"joinery_run":sha(Path(__file__)),"closeword_run":sha(Path(__file__).with_name("closeword_run.py"))}


def packet(h,i,a,k):
    assert k in ("exam","repeat")
    return fit.folder(h,i,a)/(k+".json")


@torch.no_grad()
def single(home,i,a,model,y,pool,tokens,labels,parent,reverse,reader,extra,offset):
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
            same=("write",)
            for key in ("case","length","read0","read1",*same):
                assert parent[j+b][key]==data[key],(j+b,key)
            paths[j+b]=data
    current=digest(model.cell.state_dict())
    assert current!=reader["storage"]
    assert digest(model.add.state_dict())==reader["extra"]
    assert digest(offset.state_dict())==y["history"][-1]["net"]
    doc=dict(seed=i,arm=a,deck=DECK,parent=reader["parent"],course=pin(y["cfg"]),read=y["mark"]["hash"],scripts=code(),
             retuned=current,stories=extra,ticks=ticks,delta=round(delta*1.e9),data=[paths[k]for k in range(len(tokens))])
    if reverse:assert doc==read(packet(home,i,a,"exam"))["proof"]
    phase="repeat"if reverse else"exam"
    file=packet(home,i,a,phase)
    stamp=pin(doc)
    if file.exists():assert read(file)["proof"]==doc
    else:save(file,dict(proof=doc,stamp=stamp,seconds=time.monotonic()-start,forward_ns=ns))
    print("JOINERY",i,a,phase,len(paths),stamp[:12],round(ns/1.e9,3),doc["delta"],flush=True)


@torch.no_grad()
def monitor(i,arm,model,pool,lex,reverse):
    series=[]
    for block in range(8):
        for (origin,side)in jobs(block):
            for name in PANELS:
                series.append((origin[0],side,name,*origin[-1][name][side][:3]))
    (ids,tags),_=pack(lex,[t[3:]for t in series])
    assert len(ids)==480
    earned={}
    for k in (range(len(ids)-B,-1,-B)if reverse else range(0,len(ids),B)):
        timepoints=ids[k:k+B]
        active=timepoints>=8
        x=F.embedding(timepoints,pool)
        v,mem,g,r,d=m.inspect(model,x,active,"split")
        w=m.weight(m.expanded(g,r),d)
        gap=(v-(x*w.unsqueeze(-1)).sum(1)/64).abs().amax(1)
        assert gap.max()<=2.e-6
        observed=tell(w,tags[k:k+B],1)
        observed.update(level0=integer(d[:,0]),level1=integer(d[:,1]),gap=integer(gap))
        for j in range(B):
            idx,side,name,phrase,*_=series[k+j]
            s=dict(seed=i,arm=arm,j=idx,side=side,panel=name,cue=pin(phrase),
                **{key:v[j]for key,v in observed.items()})
            s.update(chosen=strict(s))
            earned[k+j]=s
    return [earned[j]for j in range(len(series))]


def run(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    lex,pool,profile,bank,extra,receipt=fit.source(h,out,i)
    assert pin(exam())==DECK
    (tokens,roles),_=pack(lex,[v[2:]for v in exam()])
    other,projections,reader,author=inputs(h,out,i)
    assert torch.equal(pool,projections["before"])
    assert digest(reader.state_dict())==digest(Current(bank,extra).state_dict())
    rev=phase=="repeat"
    baseline=read(fit.fp.packet(h,i,"full_quick","exam"))["proof"]["data"]
    assert len(baseline)==len(exam())
    controls={w:monitor(i,"quick",reader,p,other,rev)for w,p in projections.items()}
    for a in (ARMS[::-1]if rev else ARMS):
        offset,_,fitted=fit.load(h,i,a,receipt)
        cell=Current(fit.apply_rows(bank,offset),extra).eval()
        write=dict(source=author,compare=controls,results={w:monitor(i,a,cell,p,other,rev)
                       for w,p in projections.items()})
        single(h,i,a,cell,fitted,pool,tokens,roles,baseline,rev,receipt,write,offset)
        assert digest(bank.state_dict())==receipt["storage"]
        guard(h,start)
    assert digest(pool)==profile["surface"]


if __name__=="__main__":
    fit.ready()
    assert sys.argv[3]in ("exam","repeat")
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
