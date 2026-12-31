"""SCOREPOOL | Reject or exhibit monotone intact-score explanations.

Trusted public tables only for 'measure'. 'read' adds PyTorch and a trusted
local working directory from the corresponding fresh training run.
"""
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction
import argparse
import math
import shutil
import struct
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import fourcornersr as plan
import transversal_cover as cv

UNIT=2**149
T=Fraction.from_float(io.GAP)*UNIT
assert T.denominator==1
GAP=int(T)


def code(x):
    assert math.isfinite(x)
    n,=struct.unpack("<I",struct.pack("<f",x))
    return n


def scaled(i):
    x,=struct.unpack("<f",struct.pack("<I",int(i)))
    assert math.isfinite(x)
    a,b=x.as_integer_ratio()
    assert UNIT%b==0
    return a*(UNIT//b)


def recover(c,folder,training,exam,root,raw,reverse,tick,write):
    import torch
    import factortable_exam as parent
    import grover_run as base
    tr=training.engine()
    tr.setup()
    home=tr.access(root/c.PREFIX)
    exam.verify(tr,home)
    entries={}
    with torch.no_grad():
        for job in sorted(c.order(),reverse=reverse):
            tick()
            t,s,d=job
            spec,model,opt,_,_=tr.make(job)
            receipt=tr.restore(home/c.name(*job),8000,spec,model,opt)
            assert base.digest(model.state_dict())==receipt["model"]
            model.eval()
            data,_=tr.data(t,d,final=True)
            x=data[1]
            z=model(x.flip(0) if reverse else x)[0]
            if reverse:
                z=z.flip(0)
            assert z.shape==(115,23) and z.dtype==torch.float32
            assert torch.isfinite(z).all()
            assert parent.classify(z).tolist()==raw[job][300:415].tolist()
            for i,vec in enumerate(z.tolist()):
                row=dict(table=t,seed=s,arm=d,index=i)
                row.update({f"p{k}":code(v) for k,v in enumerate(vec)})
                entries[job+(i,)]=row
    assert len(entries)==4140
    io.save(folder+"logits",(entries[k] for k in sorted(entries)),write,per=2100)


def vectors(c,folder,raw):
    scores=defaultdict(dict)
    for r in io.load(folder+"logits"):
        job=int(r["table"]),int(r["seed"]),r["arm"]
        i=int(r["index"])
        vec=tuple(scaled(r[f"p{k}"]) for k in range(23))
        top=sorted(range(23),key=lambda k:-vec[k])
        high=top[0] if vec[top[0]]-vec[top[1]]>GAP else 23
        assert 0<=i<115 and i not in scores[job] and high==raw[job][300+i]
        scores[job][i]=vec
    assert set(scores)==set(c.order())==set(raw)
    assert all(len(v)==115 for v in scores.values())
    return {job:[p[i] for i in range(115)] for job,p in scores.items()}


def rivals(x,target,gap=None):
    """Bit j means that this intact vector favors j weakly, or by > gap."""
    assert 0<=target<len(x)
    def passes(j):
        if gap is None:
            return x[j]>=x[target]
        return x[j]-x[target]>gap
    return sum(1<<j for j in range(len(x)) if j!=target and passes(j))


def flags(edges,groups,labels,scores,gap=None):
    """One count, 0 to 2, at each eligible row by column incidence."""
    m=len(edges)
    out=np.zeros((m,m),np.int8)
    used=set()
    for rc in groups:
        for r,c in rc:
            rows=[i for i,e in enumerate(edges) if e[0]==r]
            cols=[i for i,e in enumerate(edges) if e[1]==c]
            for view in (0,1):
                probs=scores[view]
                y=labels[(r,c)][view]
                a={i:rivals(probs[i],y,gap) for i in rows+cols}
                for i in rows:
                    for j in cols:
                        assert (view,i,j) not in used
                        used.add((view,i,j))
                        out[i,j]+=bool(a[i]&a[j])
    return out


def partitions(n,edges,blocks,reverse,cap,tick):
    """For each corner obtain a disjoint cover of the same assignments."""
    for size,masks in cv.blocks(n,edges,reverse=reverse,cap=cap):
        tick()
        allbits=(1<<size)-1
        parts={}
        for group in blocks:
            for r,c in group:
                current=[]
                seen=0
                for i,(x,_) in enumerate(edges):
                    if x!=r:
                        continue
                    for j,(_,y) in enumerate(edges):
                        if y!=c:
                            continue
                        t=masks[i]&masks[j]
                        if t:
                            assert not seen&t
                            seen|=t
                            current.append((i,j,t))
                assert seen==allbits and (r,c) not in parts
                parts[r,c]=current
        yield size,allbits,parts


def allowed(pairs,a):
    good=0
    for i,j,m in pairs:
        if a[i,j]:
            good|=m
    return good


def frequency(full,group,parts,dy):
    levels=[full]
    for xy in group:
        groups=[0]*3
        for i,j,w in parts[xy]:
            groups[dy[i,j]]|=w
        assert groups[0]|groups[1]|groups[2]==full
        future=[0]*(len(levels)+2)
        for count,bitmap in enumerate(levels):
            if bitmap:
                for j,z in enumerate(groups):
                    if z:
                        future[count+j]|=bitmap&z
        levels=future
    assert len(levels)==9 and sum(z.bit_count() for z in levels)==full.bit_count()
    return levels


def coverage(chunk,levels,allbits):
    """Distribution of simultaneous d=8 counts, including no success."""
    a=[allbits]
    for success,levels0 in zip(chunk,levels,strict=True):
        y=success&levels0[-1]
        following=[0]*(len(a)+1)
        for n,b in enumerate(a):
            if b:
                hit=b&y
                following[n]|=b^hit
                following[n+1]|=hit
        a=following
    assert sum(x.bit_count() for x in a)==allbits.bit_count()
    return Counter({j:z.bit_count() for j,z in enumerate(a) if z})


def levels_by_case(n,edges,blocks,tests,copy,d,robust,reverse,tick,cap=2**18):
    """one rectangle, four source combinations, eight probes per assignment"""
    hist=defaultdict(Counter)
    frequency8=defaultdict(Counter)
    num=0
    keys=sorted(tests,reverse=reverse)
    for size,full,parts in partitions(n,edges,blocks,reverse,cap,tick):
        num+=size
        for slot in sorted(copy,reverse=reverse):
            tick()
            free=[]
            levels=[]
            hard=[]
            for group in blocks:
                good=full
                for xy in group:
                    good&=full^allowed(parts[xy],copy[slot])
                f=frequency(full,group,parts,d[slot])
                g=frequency(full,group,parts,robust[slot])
                assert g[8]&f[8]==g[8] and f[8]&good==f[8]
                free.append(good)
                levels.append(f)
                hard.append(g)
            for k in keys:
                if k[:3]!=slot:
                    continue
                won=[]
                for j,group in enumerate(blocks):
                    ok=full
                    for xy in group:
                        ok&=allowed(parts[xy],tests[k])
                    won.append(ok)
                    clean=free[j]
                    for tag,mask in (("all",full),("eligible",clean),
                                     ("complete",ok),("both",ok&clean)):
                        target=hist[k,tag]
                        for r,bits in enumerate(levels[j]):
                            target[r]+=(bits&mask).bit_count()
                    hist[k,"robust"][8]+=(hard[j][8]&ok).bit_count()
                    hist[k,"robust_all"][8]+=hard[j][8].bit_count()
                frequency8[k,"exact"].update(coverage(won,levels,full))
                frequency8[k,"robust"].update(coverage(won,hard,full))
    return num,hist,frequency8


def totals(prefix):
    old=defaultdict(Counter)
    for row in io.load(prefix+"patterns"):
        key=int(row["table"]),int(row["seed"]),int(row["decay"]),row["split"],row["mode"]
        j=int(row["pattern"])
        assert j not in old[key]
        old[key][j]=int(row["matches"])
    assert len(old)==1188
    return old


def moments(counter):
    n=sum(counter.values())
    a=n-counter[0]
    b=max(k for k in counter if counter[k])
    h=sum(i*j for i,j in counter.items())
    assert 0<=a<=h<=a*b<=6*n
    return a,b,h


def grade(c,prefix,folder,runner,raw,answers,reverse,tick,write):
    import scorepool_check as other
    scores=vectors(c,folder,raw)
    old=totals(prefix)
    practice=all(np.array_equal(raw[k][:300],[y for _,_,y in c.decks(k[0],k[2])[0]])
                 for k in raw)
    clear=all(23 not in raw[k][300:415] for k in raw)
    summaries={}
    freqs={}
    panels=[]
    for t in sorted(c.TABLES,reverse=reverse):
        tick()
        edges,_,fields=runner.grouping(t,answers,raw)
        assert len(fields)==132 and len(edges)==115
        idx,l,r,sites=c.assignment(t)
        blocks=[[c.full(t)[i][:2] for i in group] for group in sites]
        labels={c.full(t)[i][:2]:(x,y) for i,x,y in zip(idx,l,r,strict=True)}
        copy,dy,robust={}, {}, {}
        tests={key:vals[0] for key,vals in fields.items()}
        for k in fields:
            assert np.array_equal(copy.setdefault(k[:3],fields[k][1]),fields[k][1])
        for u in copy:
            rows=[scores[(t,u[1],name if u[2] else name+"0")]for name in ("left","right")]
            dy[u]=flags(edges,blocks,labels,rows)
            robust[u]=flags(edges,blocks,labels,rows,GAP)
        n,hist,feat=levels_by_case(23,edges,blocks,tests,copy,dy,robust,reverse,tick)
        print("Bitmap",t,n,round(tick(),3),flush=True)
        independent=other.cross(c,t,io,folder,raw,answers,reverse,tick)
        print("Independent",t,n,round(tick(),3),flush=True)
        for key in sorted(tests,reverse=reverse):
            t,s,d,g=key
            reach={k:hist[key,k] for k in ("all","complete","eligible","both")}
            assert sum(reach["all"].values())==6*n
            for tag,mode in (("complete","paired"),("eligible","eligible"),("both","strict")):
                tab=old[key+(mode,)]
                assert sum(tab.values())==n
                assert sum(i.bit_count()*v for i,v in tab.items())==sum(reach[tag].values())
            for i in range(9):
                assert reach["both"][i]<=min(reach["eligible"][i],reach["complete"][i])
                assert max(reach["eligible"][i],reach["complete"][i])<=reach["all"][i]
            if clear:
                assert reach["eligible"][8]==reach["all"][8]
                assert reach["both"][8]==reach["complete"][8]
            base=dict(table=t,seed=s,decay=d,split=g)
            for tag,tab in reach.items():
                freqs[key+(tag,)]=dict(**base,mode=tag,**{f"d{i}":tab[i] for i in range(9)})
            ce=feat[key,"exact"]
            cr=feat[key,"robust"]
            if (d,g)==(1,"physical"):
                assert tuple(ce[x] for x in range(7))==independent[s]
            assert sum(ce.values())==sum(cr.values())==n
            a,b,h=moments(ce)
            ra,rb,rh=moments(cr)
            assert a>=ra and b>=rb and h>=rh
            u=reach["all"][8]
            ru=hist[key,"robust_all"][8]
            assert h==reach["complete"][8]<=u
            assert rh==hist[key,"robust"][8]<=ru<=u
            complete=sum(reach["complete"].values())
            some=complete-reach["complete"][0]
            individuals=sum(x*w for x,w in reach["complete"].items())
            summaries[key]=dict(**base,N=n,A8=a,B8=b,H8=h,U8=u,RA8=ra,RB8=rb,RH8=rh,RU8=ru,
                                complete=complete,some=some,individuals=individuals,
                                **{f"k{i}":ce[i] for i in range(7)},
                                **{f"r{i}":cr[i] for i in range(7)})
    for table in c.TABLES:
        for seed in c.STARTS:
            k=table,seed,1,"physical"
            g=summaries[k]
            alt=[summaries[d] for d in summaries if d[:2]==k[:2] and d!=k]
            assert len(alt)==43
            m=max(a["A8"] for a in alt)
            rm=max(a["RA8"] for a in alt)
            panels.append({x:g[x] for x in ("table","seed","N","complete","some",
                        "individuals","U8","H8","B8","A8","RU8","RH8","RB8","RA8")})
            panels[-1].update(best=m,robust_best=rm,practice=int(practice),clear=int(clear),
                             met=int(practice and clear and g["A8"]>m))
    io.save(folder+"freq",(freqs[k]for k in sorted(freqs)),write)
    io.save(folder+"counts",(summaries[k]for k in sorted(summaries)),write)
    io.save(folder+"groups",panels,write)
    print(*panels[0].keys())
    for row in panels:
        print(*row.values())
    print("Met",sum(row["met"] for row in panels),"of",len(panels))


def main():
    started=time.monotonic()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("read","measure"))
    cli.add_argument("work",type=Path,nargs="?")
    cli.add_argument("--elapsed",type=float,default=0.0)
    cli.add_argument("--original",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    assert not (a.reverse and a.write)
    assert 0<=a.elapsed<5400
    if a.original:
        c=plan.old
        prefix="fourcorners_"
        folder="scorepool_first_"
        import fourcorners_train as train
        import fourcorners_exam as ex
        import fourcorners_enumerate as v
        runner=v.ind
    else:
        c=plan.design()
        prefix=plan.PREFIX
        folder="scorepool_fresh_"
        train=plan.trainer(c)
        ex=plan.examiner(c,train)
        runner=plan.traverse(c).ind
    def tick():
        d=time.monotonic()-started
        if d+a.elapsed>=5400:
            raise TimeoutError("SCOREPOOL budget")
        return d
    def space():
        if shutil.disk_usage(HERE).free<17*2**30:
            raise OSError("free space")
        if sum(p.stat().st_size for p in io.FILES.glob("factortable_"+folder+"*"))>80*2**20:
            raise OSError("records exceed allowance")
    space()
    answers,raw=runner.predictions()
    if a.command=="read":
        if not a.work:
            cli.error("read requires the corresponding training directory")
        recover(c,folder,train,ex,a.work,raw,a.reverse,tick,a.write)
    elif a.work:
        cli.error("measure takes only public data")
    else:
        grade(c,prefix,folder,runner,raw,answers,a.reverse,tick,a.write)
    space()
    print("Elapsed",round(tick(),3))


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions enabled")
    main()
