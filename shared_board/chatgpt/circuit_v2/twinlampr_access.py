"""TWINLAMPR examiner. Which remembered alternatives can still win on this route?"""
from pathlib import Path
import sys,time,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from twinlampr_run import (packet,fit,pin,read,sha,digest,torch,m,c,B,F,DECK,guard,code)
from twinlamp_counts import result
from loom_counts import rows,buckets
from report import output

EPS=1.e-5
S=10**8


def passes(rows,role,d):
    w=rows@d
    best=int(w.argmax())
    top=round(S*w[best])
    return int(role[best] and top>round(S*np.partition(w,-2)[-2])
               and 2*top>=S and 2*round(S*w[role].sum())>round(S*w.sum()))


def witness(rows,role,eps=EPS):
    """Homogeneous ranking and majority. Increase scale up to max(read)=1.
    Try both square edges and every possible top piece. Intersect half-lines.
    At eps=0 ties on boundaries count only as possible, never as certified.
    """
    assert rows.shape==(len(role),2)and np.isfinite(rows).all()and rows.min()>=0.
    mass=rows[role].sum(0)-rows[~role].sum(0)
    for top in np.flatnonzero(role):
        target=rows[top]
        if target.sum()<.5:continue
        ranking=target-np.delete(rows,top,axis=0)
        constraints=np.vstack((target,mass,ranking))
        lower=np.full(len(constraints),eps,dtype=np.float64)
        lower[0]=.5+eps
        for j in (0,1):
            a=constraints[:,j]
            b=lower-constraints[:,1-j]
            if np.any((a==0)&(b>0)):continue
            lo=max(0.,np.max(b[a>0]/a[a>0],initial=0.))
            hi=min(1.,np.min(b[a<0]/a[a<0],initial=1.))
            if hi<lo:continue
            u=np.ones(2)
            u[j]=(lo+hi)/2
            assert (constraints@u>=lower-1.e-10).all()
            if eps:assert passes(rows,role,u)
            return u
    return None


def test():
    a=np.eye(2)
    for j in [0,1]:
        q=np.arange(2)==j
        assert witness(a,q)is not None
        assert witness(.49*a,q,0)is None
        assert witness(.5*a,q,0)is not None and witness(.5*a,q)is None
        assert witness(np.ones((2,2)),q)is None
        assert witness(np.ones((2,2)),q,0)is not None
    triangular=np.array([[.42,.42],[.55,.01],[.01,.09]])
    s=np.array([True,False,False])
    assert witness(triangular,s)is not None
    assert not passes(triangular,s,[1.,0.])and not passes(triangular,s,[0.,1.])
    rng=np.random.default_rng(2357641)
    grid=np.array([[x,y]for x,y in itertools.product(np.arange(21)/20,repeat=2)])
    for _ in range(250):
        data=rng.uniform(0,1,(5,2))
        role=rng.random(len(data))<.4
        v=data@grid.T
        top=v.max(0)
        anyhit=np.any(role[v.argmax(0)]&(top>.5+EPS)&(2*v[role].sum(0)>v.sum(0)+EPS)
                      &(top-np.partition(v,-2,axis=0)[-2]>EPS))
        hard=witness(data,role)
        loose=witness(data,role,0.)
        assert not anyhit or hard is not None
        assert hard is None or loose is not None
    print("TWINLAMPR known, impossible, ties, mixed and 250 comparisons with a grid",flush=True)


@torch.no_grad()
def study(h,root,i):
    start=time.monotonic()
    guard(h,start)
    lex,pool,info=fit.surface(h,root,i)
    model,_,trained=fit.load(h,i,"guide",info)
    x,y=(read(packet(h,i,"guide",t))for t in ("exam","repeat"))
    raw=x["proof"]
    prior,=[v for v in rows("runs","twinlampr")if v["arm"]=="guide"and v["seed"]==i]
    assert raw==y["proof"]and x["stamp"]==pin(raw)==y["stamp"]==prior["exam"]
    assert raw["scripts"]==code()and raw["read"]==trained["mark"]["hash"]
    allrows=c.deck()
    (ids,roles),sig=fit.pack(lex,[v[2:]for v in allrows])
    assert pin(allrows)==DECK and sig==fit.HELD
    records=[]
    for j in range(0,len(ids),B):
        if not any(q[0]in c.POST for q in allrows[j:j+B]):continue
        tokens=ids[j:j+B]
        z,bank,g,r,d=m.inspect(model,F.embedding(tokens,pool),tokens.ge(8),"split")
        final=m.expanded(g,r)
        for b in range(len(z)):
            ix=j+b
            panel,group,query,_,_=allrows[ix]
            if panel not in c.POST:continue
            check=raw["data"][ix]
            assert pin(query)==check["case"]and digest(z[b])==check["state"]and digest(bank[b])==check["memory"]
            assert digest(g[b])==check["write"]and digest(r[b])==check["hold"]
            mask=roles[ix].numpy()
            end=np.flatnonzero(mask)[-1].item()+1
            # Last source token, before punctuation and before any delay.
            keep=(mask[:end]>0)
            assert torch.equal(tokens[b,:end],tokens[b^1,:end])
            assert torch.equal(g[b,:end],g[b^1,:end])and torch.equal(r[b,:end],r[b^1,:end])
            assert np.all(mask[:end][keep]==3-roles[j+(b^1),:end].numpy()[keep])
            donor=d[b^1].double().numpy()
            here=d[b].double().numpy()
            first=m.expanded(g[b:b+1,:end],r[b:b+1,:end])[0].double().numpy()
            second=final[b].double().numpy()
            assert np.all(first+2.e-6>=second[:end])
            for tag,w in (("before",first),("after",second)):
                good=mask[:len(w)]==1
                other=mask[:len(w)]==2
                assert good.any()and other.any()
                slot=int(np.argmax(good)>np.argmax(other))
                assert slot==ix%2
                aim=np.eye(2)[slot]
                raw_sum=g[b].double().numpy()[:len(w)][good].sum(0)
                kept=w[good].sum(0)
                pre=first[good[:end]].sum(0)
                survival=kept.sum()/max(pre.sum(),1.e-12)
                u=witness(w,good)
                v=witness(w,good,0.)
                assert u is None or v is not None
                p=passes(w,good,here)
                xfer=passes(w,other,donor)
                if tag=="after":
                    # Small rounding differences can affect ties near 1.
                    assert abs(float(w[good].sum(0)@here)-check["mass"]/S)<5.e-6
                records.append(dict(seed=i,panel=panel,group=group,index=ix,slot=slot,time=tag,
                    possible=int(v is not None),robust=int(u is not None),pure=passes(w,good,aim),
                    native=p,swap=xfer,observed=result(check),exchanged=result(check,"route"),
                    wrote=round(S*raw_sum[slot]/max(1.e-12,raw_sum.sum())),read=round(S*here[slot]),
                    strength=round(S*kept[slot]),survival=round(S*survival),case=check["case"],
                    contacts=digest(torch.from_numpy(w)),certificate="none"if u is None else pin(u.tolist())))
        guard(h,start)
    assert len(records)==3*192*2
    assert digest(model.state_dict())==trained["history"][-1]["net"]
    return records


def totals(data):
    counts=[];gates=[]
    for (i,panel,stage),block in buckets(data,"seed","panel","time").items():
        assert len(block)==192
        for q,u in zip(block[::2],block[1::2],strict=True):
            assert q["slot"]==0 and u["slot"]==1 and q["index"]==u["index"]-1
            if stage=="before":assert u["contacts"]==q["contacts"]
        counts.append(dict(seed=i,panel=panel,time=stage,
             **{k:sum(x[k]*y[k]for x,y in zip(block[::2],block[1::2],strict=True))
                 for k in ("robust","possible","pure","native","swap","observed","exchanged")},
             disagreements=sum(x["observed"]!=x["native"]or x["exchanged"]!=x["swap"]for x in block),
             **{k+str(slot):round(sum(r[k]for r in block if r["slot"]==slot)/96)
                          for k in ("wrote","read","strength","survival")for slot in range(2)}))
    for (i,panel),q in buckets(counts,"seed","panel").items():
        a,b=q
        assert (a["time"],b["time"])==("before","after")
        gates.append(dict(seed=i,panel=panel,before=a["robust"],after=b["robust"],
                         archive=b["observed"],exchange=b["exchanged"],pure=a["pure"],
                         recheck=int(a["robust"]<48),protect=int(a["robust"]>=80 and b["possible"]<=24)))
    return dict(support=counts,bounds=gates)


def main():
    test()
    if len(sys.argv)>1:
        fit.ready()
        h,root=map(Path,sys.argv[1:3])
        data=[x for i in range(1,4)for x in study(h,root,i)]
        for k,group in dict(access=data,**totals(data)).items():
            for j in range(0,len(group),320):output(f"twinlampr_{k}_{j//320+1:03d}.csv",group[j:j+320])
    if len(sys.argv)>1 or (Path(__file__).parent/"metrics/twinlampr_bounds_001.csv").exists():
        data=list(rows("access","twinlampr"))
        for k,group in totals(data).items():assert group==list(rows(k,"twinlampr"))
        for x in totals(data)["bounds"]:print("TWINLAMPR",*x.values())


if __name__=="__main__":main()
