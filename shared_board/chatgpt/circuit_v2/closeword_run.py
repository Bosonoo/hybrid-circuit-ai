"""CLOSEWORD. Matched frozen runs. Reversible interventions on phrase positions for diagnosis."""
import sys,shutil,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import closeword_cases as c
import vignette_run as prior
import spotlightr_fit as base
from book_cell import norm
from buckle_cell import Current
from twinlamp_cell import expanded,weight
from twinlamp_run import tell,integer,torch,F
from vignette_run import fit,pin,read,sha,save,strict,fingerprint,rows
from fullspan_fit import digest


ROOT="v2closeword28"
DECK="37317754f04a98ec4844ab93779c2f5e1e526aabed4c7f47de0f102845af0035"
B=32


def code():
    return {**prior.code(),"closeword_run":sha(Path(__file__)),
            "closeword_cases":sha(Path(__file__).with_name("closeword_cases.py"))}


def file(h,i,p):
    assert h==h.resolve()and i in (1,2,3)and p in ("exam","repeat")
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((v/".git").exists()for v in (d,*d.parents))
    return d/(p+".json")


def bounds(h,t,i):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>=17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT/str(i)).glob("*")if p.is_file())<2**30


@torch.no_grad()
def inputs(h,out,i):
    story=prior.original(h,i)
    checked,=[r for r in rows("runs","vignette")if r["seed"]==i and r["arm"]=="quick"]
    assert checked["prior"]==pin(story)
    cell,codec,pool,meta=prior.prior.fit.parent(h,out,i)
    extra,_,mark=prior.prior.restore(h,i,"quick_true",meta)
    assert digest(cell.state_dict())==checked["body"]==meta["body"]
    author,lex,_,receipt=fit.ready(h,out,i,"select","cpu")
    assert fingerprint(author.state_dict())==story["model"]["model"]
    w=author.writer
    assert digest(w.base.embedding.weight)==meta["lexicon"]
    assert digest(w.goal.contacts.weight)==checked["contact"]
    current=w.goal.contacts(norm(w.base.embedding.weight*math.sqrt(640.))).float().tanh()
    assert current.shape==pool.shape==(4096,128)
    assert bool(torch.equal(current,pool))==bool(checked["inputs"])
    assert receipt["model"]==checked["start"]
    ref,=[r for r in rows("runs","fullspan")if r["seed"]==i and r["arm"]=="full_quick"]
    assert ref["reader"]==digest(extra.state_dict())
    data=dict(old=meta["surface"],updated=digest(current),reader=ref["reader"],
              before=ref["exam"],current=checked["exam"],trained=checked["start"],source=checked["prior"])
    assert all(lex.ids(x)==codec.ids(x)for x in c.BRIDGES.values())
    return codec,{"before":pool,"current":current},Current(cell,extra).eval(),data


def prepare(lex):
    plans=c.deck()
    assert pin(plans)==DECK
    (ids,tags),receipt=base.pack(lex,[(s+b+e,yes,no)for *_,s,b,e,yes,no in plans])
    joins=torch.zeros_like(ids,dtype=torch.bool)
    last=joins.clone()
    begin=torch.zeros(len(plans),dtype=torch.long)
    end=begin.clone()
    for j,(*_,s,b,e,yes,no)in enumerate(plans):
        prefix,mid,tail=[list(lex.ids(t))for t in (s,b,e)]
        assert ids[j,ids[j]>0].tolist()==prefix+mid+tail
        n=len(prefix)
        joins[j,n:n+len(mid)]=True
        begin[j]=n-1
        end[j]=n+len(mid)-1
        if mid:
            assert len(mid)>=2 and lex.t.decode([mid[-1]-8])==b[-1]
            last[j,end[j]]=True
    assert not (joins&tags.gt(0)).any()and ids.shape[1]==96
    return ids,tags,joins,last,begin,end,receipt


def projection(g,r,read,tag):
    w=weight(expanded(g,r),read)
    info=tell(w,tag,1)
    info["other"]=integer((w*tag.eq(2)).sum(1))
    return info


def inspect(model,x,vis):
    z,g,r,d=model.controls(x,vis,torch.zeros_like(vis),model.initial(len(x))[0],"split")
    return z,g,r,d


@torch.no_grad()
def branch(model,pool,series,u,i,side):
    idx=torch.arange(u,u+B)
    ids,tag,joins,last,begin,end=[s[idx]for s in series]
    x=F.embedding(ids,pool)
    vis=ids.ge(8)
    n=torch.arange(len(idx))
    _,g,r,d=inspect(model,x,vis)
    assert g.isfinite().all()and r.isfinite().all()and d.isfinite().all()
    if u%256==0:
        before=projection(g,r,d[:,-1],tag.roll(1,1))
        assert before and all(torch.equal(y,z)for y,z in zip((g,r,d),inspect(model,x,vis)[1:],strict=True))
    sustain=torch.where(joins.unsqueeze(-1),r,1.).prod(1)
    cap=torch.where(last.unsqueeze(-1),r,1.).prod(1)
    prefix=d[n,begin]
    evidence=integer((g*joins.unsqueeze(-1)).sum((1,2)))
    middle=d[n,end]
    read=d[:,-1]
    probe={"r0":sustain[:,0],"r1":sustain[:,1],"punct0":cap[:,0],"punct1":cap[:,1],
           "original0":prefix[:,0],"original1":prefix[:,1],"middle0":middle[:,0],"middle1":middle[:,1],
           "read0":read[:,0],"read1":read[:,1]}
    stats={a:integer(v)for a,v in probe.items()}
    stats.update(entered=evidence,length=vis.sum(1).tolist(),extra=joins.sum(1).tolist())
    for cut in c.CUTS:
        if cut=="normal":q=torch.arange(len(idx))
        else:q=torch.tensor([j for j in range(B)if cut in c.modes(c.deck()[j+u])],dtype=torch.long)
        if len(q)==0:continue
        a,b=g[q],r[q]
        mu=joins[q].unsqueeze(-1)
        if cut in ("no_send","neither"):a=a.masked_fill(mu,0.)
        if cut in ("no_decay","neither"):b=b.masked_fill(mu,1.)
        if cut=="punct":b=b.masked_fill(last[q].unsqueeze(-1),1.)
        measures=projection(a,b,read[q],tag[q])
        for k,j in enumerate(q.tolist()):
            entry=c.deck()[j+u]
            start,order,lead,panel,bridge,previous=entry[:6]
            data=dict(seed=i,surface=side,index=j+u,j=start,side=order,lead=lead,panel=panel,bridge=bridge,
                      source=previous,cut=cut,case=pin(entry),**{p:v[j]for p,v in stats.items()},
                      **{p:v[k]for p,v in measures.items()})
            data["chosen"]=strict(data)
            yield data


def run(h,out,i,stage):
    ref=file(h,i,stage)
    ref.parent.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    bounds(h,t,i)
    lex,pool,model,origin=inputs(h,out,i)
    token,*other,encoded=prepare(lex)
    assert len(token)%B==0
    rows0=[]
    signal=digest(model.state_dict())
    ranges=[(name,j)for name in c.SURFACES for j in range(0,len(token),B)]
    for name,j in (ranges[::-1]if stage=="repeat"else ranges):
        rows0.extend(branch(model,pool[name],(token,*other),j,i,name))
    rows0.sort(key=lambda r:(r["surface"],r["index"],r["cut"]))
    assert len(rows0)==18816 and digest(model.state_dict())==signal
    assert digest(pool["current"])==origin["updated"]and digest(pool["before"])==origin["old"]
    p=dict(seed=i,origin=origin,code=code(),deck=DECK,encoded=encoded,model=signal,observed=rows0)
    proof=pin(p)
    if stage=="repeat":assert read(file(h,i,"exam"))["proof"]==p
    if ref.exists():assert read(ref)["proof"]==p
    else:save(ref,dict(proof=p,stamp=proof,seconds=time.monotonic()-t))
    bounds(h,t,i)
    print("CLOSEWORD",i,stage,len(rows0),proof[:12],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    base.ready()
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
