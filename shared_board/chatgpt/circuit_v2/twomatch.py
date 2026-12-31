"""TWOMATCH. First and reverse counts from public responses only."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import fourcornersr as plan
import twomatch_rank as rank
import twomatch_count as method
import twomatch_check as second


def inputs(c,prefix,reverse):
    # Independently check the deposited alphabet and the original diagonal.
    data=defaultdict(dict)
    lookup={}
    for r in io.load(prefix+"letters"):
        k=(int(r["table"]),int(r["seed"]),r["arm"],r["split"])
        j=int(r["stripe"])
        assert j not in data[k] and int(r["step"])==8000
        data[k][j]=r["choices"]
    intact={}
    practice={}
    for r in io.load(prefix+"runs"):
        job=t,s,arm=int(r["table"]),int(r["seed"]),r["arm"]
        k=(*job,r["split"])
        assert int(r["step"])==8000 and r["mask"]==c.principal_masks()[r["split"]]
        assert k not in lookup
        bars=[data[k][j] for j in range(len(data[k]))]
        assert c.signature(bars)==r["digest"]
        diag=tuple(io.decode(r["monitor"],115))
        assert diag==intact.setdefault(job,diag)
        eq=tuple(io.decode(r["practice"],300))==tuple(v for x,y,v in c.decks(t,arm)[0])
        assert practice.setdefault(job,eq)==eq
        lookup[k]=tuple(io.unpacked(bars,115**2))
        assert lookup[k][::116]==diag
    assert set(lookup)==set(data)=={(*j,v) for j in c.order() for v in c.principal_masks()}
    if reverse:
        run=plan.traverse(c).ind if prefix==plan.PREFIX else c.private("fourcorners_enumerate").ind
        matrices,natural=run.predictions()
        for k,v in matrices.items():
            assert tuple(map(int,v.ravel()))==lookup[k]
        assert all(intact[k]==tuple(map(int,v[300:415]))for k,v in natural.items())
        return (matrices,natural),practice,intact
    return lookup,practice,intact


def expected(prefix):
    census=defaultdict(dict)
    for r in io.load(prefix+"patterns"):
        mode=r["mode"]
        if mode not in ("paired","strict"):
            continue
        k=int(r["table"]),int(r["seed"]),int(r["decay"]),r["split"],mode
        i=int(r["pattern"])
        assert i not in census[k] and i.bit_count()==int(r["complete"])
        census[k][i]=int(r["matches"])
    assert len(census)==792
    return census


def flag(n,unclear,v):
    a,b=v
    return int(n==4 and not unclear and a>0 and b>0)


def evaluate(c,prefix,previous,reverse,tick):
    hist=expected(prefix)
    raw,practice,diag=inputs(c,prefix,reverse)
    audit={}
    if previous:
        for r in io.load("orderprofile_partial_orders"):
            audit[int(r["table"]),int(r["seed"]),r["mode"],int(r["block"])]=int(r["R"])
        assert len(audit)==108
    full,panels,proofs,items=[],[],[],[]
    for t in sorted(c.TABLES,reverse=reverse):
        edges=[v[:2] for v in c.full(t)[300:415]]
        rr=rank.Ranks(23,edges)
        blocks=c.BLOCKS[t]
        if reverse:
            outcomes=plan.traverse(c).ind.grouping(t,*raw) if not previous else (
                c.private("fourcorners_enumerate").ind.grouping(t,*raw))
            assert outcomes[0]==edges
            masses=list(reversed([second.minors(23,edges,x,tick) for x in reversed(blocks)]))
        else:
            masses=method.project(23,edges,blocks,tick)
        assert len(masses)==6
        assert all(sum(z.values())==rr.total for z in masses)
        for j,z in enumerate(masses):
            assert z and min(z.values())>0
            for q,w in sorted(z.items()):
                full.append(dict(table=t,block=j,row0=q[0],row1=q[1],col0=q[2],col1=q[3],weight=w))
        print("Projected",t,rr.total,sum(map(len,masses)),round(tick(),2),flush=True)
        for s in sorted(c.STARTS,reverse=reverse):
            active=[(t,s,k) for k in ("left","right","left0","right0")]
            trained=sum(practice[k] for k in active)
            unclear=sum(diag[k].count(23) for k in active)
            totals={}
            for d,base,swap in product((0,1),sorted(c.principal_masks(),reverse=reverse),(0,1)):
                name=base+("_reverse" if swap else "")
                main=d and name=="physical"
                for mode in ("paired","strict"):
                    k=t,s,d,name,mode
                    strict=mode=="strict"
                    hs=hist[k]
                    assert sum(hs.values())==rr.total
                    header=dict(table=t,seed=s,decay=d,split=name,mode=mode)
                    cur=[]
                    for j,block in enumerate(blocks):
                        if reverse:
                            h,m,_=outcomes[2][k[:4]]
                            def test(x,y,diagonal):
                                return bool(h[x,y] and not (strict and m[x,y]))
                            result,example=second.repeated(masses[j],test,edges)
                        else:
                            test=method.scalar(t,s,d,swap,base,raw,diag,block,strict)
                            result,example=method.count(masses[j],test,edges)
                        n,completed,kept,live,a,b,ab,bb,la,lb,mantel,bound=result
                        assert n==rr.total and 0<=ab<=a and 0<=bb<=b
                        assert completed==sum(w for i,w in hs.items()if i>>j&1)
                        assert (example is None)==(a+b==0)
                        assert 0<=live<=n-completed and 4*bound<=kept
                        if main and previous:
                            assert bound<=audit[t,s,mode,j]
                        row=dict(**header,block=j,N=n,complete=completed,U=kept,D=live,
                                 rows=a,cols=b,C=a+b,direct=ab+bb,row_bound=la,col_bound=lb,
                                 pair_bound=mantel,lower=bound)
                        cur.append(row)
                        if main and example is not None:
                            side,p,q=example
                            x,y=rr.extend(p),rr.extend(q)
                            u,v,one,two=rank.verify(rr,block,x,y,test)
                            assert (u,v)==(p,q)
                            proof=dict(**header,block=j,axis="r" if side==0 else "c",
                                       first=x,second=y,
                                       hits1="".join(map(str,one)),hits2="".join(map(str,two)))
                            proofs.append(proof)
                    items.extend(cur)
                    totals[d,name,mode]={key:sum(r[key] for r in cur)
                                   for key in ("C","direct","lower","rows","cols","D","complete","U")}
                    totals[d,name,mode]["positive"]=sum(r["C"]>0 for r in cur)
                    tick()
            a,b=[totals[1,"physical",m]["C"] for m in ("paired","strict")]
            for m in ("paired","strict"):
                q=totals[1,"physical",m]
                other=[v["C"] for k0,v in totals.items() if k0[2]==m and k0[:2]!=(1,"physical")]
                assert len(other)==43
                hi=max(other)
                panels.append(dict(table=t,seed=s,mode=m,N=rr.total,**q,other=hi,
                                   ties=other.count(hi),practice=trained,unclear=unclear,
                                   met=flag(trained,unclear,(a,b)),above=int(q["C"]>hi)))
            tick()
        rr.count.cache_clear()
    assert len(panels)==18 and len(items)==4752
    base_keys=("table","seed","decay","split","mode","block","row0","row1","col0","col1")
    out=[]
    for label,seq in (("local",full),("counts",items),("witness",proofs),("groups",panels)):
        if not seq:
            if label=="witness":
                continue
            raise AssertionError("missing result")
        def ordinal(r):
            return tuple(r[key] for key in base_keys if key in r)
        assert len({ordinal(r) for r in seq})==len(seq)
        out.append((label,sorted(seq,key=ordinal)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",action="store_true")
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--elapsed",type=float,default=0)
    a=p.parse_args()
    start=time.monotonic()
    assert 0<=a.elapsed<3600 and not(a.write and a.reverse)
    c,src,prefix=((plan.old,"fourcorners_","twomatch_first_") if a.original else
                  (plan.design(),plan.PREFIX,"twomatch_fresh_"))
    def tick():
        seconds=time.monotonic()-start
        if seconds+a.elapsed>=3600:
            raise TimeoutError("cohort allowance")
        return seconds
    def guard():
        tick()
        if shutil.disk_usage(HERE).free<17*2**30:
            raise OSError("free space")
        if sum(f.stat().st_size for f in io.FILES.glob("factortable_"+prefix+"*"))>32*2**20:
            raise OSError("output size")
    guard()
    tables=evaluate(c,src,a.original,a.reverse,tick)
    for label,rows in tables:
        guard()
        io.save(prefix+label,rows,a.write,per=2800)
    guard()
    for r in tables[-1][1]:
        print(*(r[k]for k in ("table","seed","mode","C","direct","other","met","above")))
    print("Elapsed",tick())


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("run isolated Python with assertions")
    main()
