"""BASCULE. Frozen two-bank reachability and exact component replacements."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bridle_run import (pin,fit,c,torch,F,exam,B,digest,packet,Current,sha,m,read,save,grades,code,restore)
from twinlampr_access import test,witness,passes
from pivot_counts import PICKS,strict
from twinlamp_run import tell
import numpy as np

ARM="quick_true"


def named(h,i,q):
    assert i in (1,2,3)and q in ("exam","repeat")
    p=h/"v2bascule28"/(q+str(i)+".json")
    assert p.resolve()==p and not any((v/".git").exists()for v in p.parents)
    return p


def opposing(data):
    donors=[]
    turns=[]
    for k,(p,j,s,x,y)in enumerate(data):
        opposite=k
        one=two=k
        if p in PICKS:
            opposite=k+1 if p=="same"else k-1 if p=="switch"else k^1
            p1,j1,t,x1,y1=data[opposite]
            assert j==j1 and (x,y)==(y1,x1) and x and y
            assert (p==p1 or {p,p1}=={"switch","same"})
            end=max(s.index(q)+len(q)for q in (x,y))
            assert s[:end]==t[:end] and s!=t
        if p in ("same","switch","quiet"):
            n=k-("same","switch","quiet").index(p)
            trio=data[n:n+3]
            assert [r[0]for r in trio]==["same","switch","quiet"]
            assert len({r[2].split(" My final decision is this.")[0]for r in trio})==1
            one,two=(n,n+1)if p=="quiet"else (n+2,n+2)
        donors.append(opposite)
        turns.append((one,two))
    assert all(donors[d]==j for j,d in enumerate(donors))
    return donors,turns


def score(block,tags,out,kind):
    x=tell(m.weight(block,out),tags,kind)
    return [strict(dict(panel=p[0],**{k:v[j]for k,v in x.items()}))
            if kind==1 else int(x["winner"][j]==2 and 2*x["mass"][j]>x["total"][j]
            and x["first"][j]>x["second"][j]and 2*x["strongest"][j]>=10**8)for j,p in enumerate(exam())]


def opportunity(w,q):
    if not q.any():return (0,0,0,0)
    a=witness(w,q)
    loose=witness(w,q,0.)
    assert a is None or loose is not None and passes(w,q,a)
    return (1,int(a is not None),int(loose is not None),
            int(max(passes(w,q,[0.,1.]),passes(w,q,[1.,0.]))))


@torch.no_grad()
def run(h,source,i,phase):
    t=time.monotonic()
    fit.guard(h,t)
    cell,lex,pool,meta=fit.parent(h,source,i)
    add,_,fit0=restore(h,i,ARM,meta)
    model=Current(cell,add).eval()
    cases=exam()
    n=len(cases)
    (ids,roles),_=fit.pack(lex,[v[2:]for v in cases])
    old,new=(read(packet(h,i,ARM,q))for q in ("exam","repeat"))
    keep=old["proof"]
    assert keep==new["proof"]and pin(keep)==old["stamp"]==new["stamp"]
    assert keep["scripts"]==code()and keep["course"]==pin(fit0["cfg"])
    before=[z for z in fit.rows("items","hasp")if z["seed"]==i and z["arm"]=="bind_paired"]
    assert len(before)==n==len(keep["data"])
    cuts=(0,len(c.deck()),n)
    blocks=[(j,min(j+B,b))for a,b in zip(cuts,cuts[1:])for j in range(a,b,B)]
    features={}
    for j,k in (blocks[::-1]if phase=="repeat"else blocks):
        x=F.embedding(ids[j:k],pool)
        live=ids[j:k]>=8
        clear=torch.zeros_like(live)
        z,bank,g,r,d0=m.inspect(model,x,live,"split")
        initial=model.initial(k-j)[0]
        state,_,_,_=cell.controls(x,live,clear,cell.initial(k-j)[0],"split")
        baseline=cell.read(state)
        adjustment,_=add.reader(x,live,None,clear)
        act=add.activity(x,live,initial[:,-1:].contiguous(),clear)
        gate=(2.*torch.sigmoid(act+add.bias)).clamp_max(1.)
        assert torch.equal(d0,(baseline+gate*adjustment).sigmoid()[:,-1])
        paired=(baseline+adjustment).sigmoid()[:,-1]
        w=m.expanded(g,r)
        info=grades(x,(z,bank,g,r,d0),live,roles[j:k],torch.arange(k-j))
        for a,idx in enumerate(range(j,k)):
            row=keep["data"][idx]
            assert all(row[v]==q[a]for v,q in info.items()if "_"not in v)
            assert all(row[v]==digest(q[a])for v,q in (("state",z),("memory",bank),("write",g),("hold",r)))
            assert all(row[v]==before[idx][v]for v in ("case","write","hold","memory"))
            assert row["case"]==pin(cases[idx][2])and row["admit"]==round(float(gate[a,-1,0])*1.e6)
            assert all(before[idx]["read"+str(t)]==round(1.e8*float(paired[a,t]))for t in (0,1))
        features[j]=[v.contiguous()for v in (w,d0,baseline[:,-1],adjustment[:,-1],gate[:,-1],paired)]
    w,actual,base,corr,level,open_=map(torch.cat,zip(*(features[j]for j in sorted(features)),strict=True))
    donor,turn=opposing(cases)
    a,b=zip(*turn)
    active=(base+corr[donor]*level).sigmoid()
    def swap_gate(t):return (base+corr*level[list(t)]).sigmoid()
    signals=dict(normal=actual,ungated=open_,cut=base.sigmoid(),routed=actual[donor],
         product=active,repeat_gate=swap_gate(a),reverse_gate=swap_gate(b))
    scored={s:score(w,roles,d,1)for s,d in signals.items()}
    for s,d in (("native",actual),("swap",actual[donor]),("replace",active)):
        scored[s+"_other"]=score(w,roles,d,2)
    table=[]
    for k,(p,g,text,correct,wrong) in enumerate(cases):
        record=keep["data"][k]
        assert scored["normal"][k]==strict(record)and scored["ungated"][k]==strict(before[k])
        mask=roles[k].numpy()
        u=w[k].double().numpy()
        if k!=donor[k]:
            assert np.array_equal(np.flatnonzero(mask==1),np.flatnonzero(roles[donor[k]].numpy()==2))
            end=int(np.flatnonzero(mask)[-1])+1
            assert torch.equal(ids[k,:end],ids[donor[k],:end])
        goal,high,low,unit=opportunity(u,mask==1)
        if goal:assert low or not scored["normal"][k]
        v=(u[mask==1].sum(1).max(initial=0.)) if goal else 0.
        table.append(dict(seed=i,index=k,panel=p,group=g,case=record["case"],paired=donor[k],
              one=a[k],two=b[k],allow=record["admit"],desired=goal,witness=high,bound=low,axis=unit,
              max_possible=round(1.e8*v),weights=digest(w[k]),old=digest(base[k]),residual=digest(corr[k]),
              **{s:d[k]for s,d in scored.items()}))
    proof=dict(seed=i,arm=ARM,parent=old["stamp"],programs={s:sha(Path(__file__).with_name(s+".py"))for s in
               ("bascule_probe","twinlampr_access","pivot_counts","twinlamp_counts","bridle_run")},
               table=table)
    if phase=="repeat":assert read(named(h,i,"exam"))["proof"]==proof
    dest=named(h,i,phase)
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():assert read(dest)["proof"]==proof
    else:save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    fit.guard(h,t)
    assert sum(f.stat().st_size for f in dest.parent.iterdir())<2**30
    print("BASCULE",phase,i,len(table),pin(proof)[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    fit.ready()
    test()
    for j in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(j),sys.argv[3])
