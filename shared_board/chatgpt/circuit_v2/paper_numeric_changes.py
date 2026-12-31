"""Trace discrepancies from the independent arithmetic audit.

Secondary follow-up. No fits or change of labels. Use only one's own
reconstructed V and X directories. See PAPER_NUMERICS_RESULTS.md.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_numerics as nr
import numpy as np

FILE = nr.HERE / "metrics" / "paper_numeric_changes_001.csv"


def extensions(edges, i, j):
    """Count matchings that include these two specified reminder edges."""
    ra,ca = edges[i]
    rb,cb = edges[j]
    if i==j or ra==rb or ca==cb:
        return 0
    rows = [[] for _ in range(23)]
    for r,s in edges:
        if r not in (ra,rb) and s not in (ca,cb):
            rows[r].append(1<<int(s))
    options=sorted([rows[k] for k in range(23) if k not in (ra,rb)],key=len)

    @lru_cache(None)
    def count(used):
        n=used.bit_count()
        if n==len(options):
            return 1
        return sum(count(used|bit) for bit in options[n] if not bit & used)

    value=count(0)
    count.cache_clear()
    return value


def original_model(net):
    """Reassemble the original binary32 model from the validated coefficients."""
    import torch
    import grover_run
    state={"embedding.weight":net.emb}
    for j, layer in enumerate(net.layer):
        for name,param in layer.items():
            state[f"layers.{j}."+name]=param
    cast={k:torch.from_numpy(a.astype(np.float32)) for k,a in state.items()}
    for name,tensor in cast.items():
        assert np.array_equal(tensor.numpy(),state[name])
    m=grover_run.Small()
    m.load_state_dict(cast)
    return m.eval()


def original_inputs(m,edges):
    import torch
    a=torch.tensor([[i+1,j+24] for i,j in edges],dtype=torch.int64)
    h=m(a)[1]
    return torch.cat((*h[0],*h[1]),dim=1)


def result32(m,h,mask):
    import torch
    # Preserve the original evaluation batch sizes, even on a near-tie.
    pairs=torch.cartesian_prod(torch.arange(115),torch.arange(115))
    a=torch.tensor(mask)
    z=[]
    for block in pairs.split(512):
        i,j=block.T
        heads=torch.where(a,h[i],h[j]).split(32,dim=1)
        signal=torch.full((len(i),1),47,dtype=torch.long)
        v=m(signal,(heads[:2],heads[2:]))[0]
        z.append(v.detach().cpu().numpy())
    return np.concatenate(z).astype(np.float64)


def detail(z,win,tag):
    u,v=np.argsort(-z,kind="stable")[:2]
    gap=float(z[u]-z[v])
    expected=int(u) if gap>nr.EPS else 23
    assert int(win)==expected
    return {f"out{tag}":expected,f"first{tag}":int(u),f"second{tag}":int(v),
            f"margin{tag}":format(gap,".12g")}


def locate(c,root,exp,record,clock):
    t,s,arm=int(record["table"]),int(record["seed"]),record["arm"]
    job=t,s,arm
    wanted=next(iter(exp.values()))[0]["model"]
    net=nr.trusted(root,c,job,wanted)
    panel=[v for deck in c.decks(t,arm,True) for v in deck]
    assert len(panel)==529
    lookup={(r,b):(k,y) for k,(r,b,y) in enumerate(panel)}
    edges=[(int(r),int(b)) for r,b,_ in panel[300:415]]
    edited=set(c.assignment(t)[0])
    base=original_model(net)
    h=original_inputs(base,edges)
    precise=net.encode(np.array(edges))
    out=[]
    for tag,(meta,f32) in exp.items():
        if time.monotonic()>=clock:
            raise TimeoutError("Trace time limit exceeded")
        mask=np.array([x=="a" for x in meta["mask"]])
        q,_=nr.donor_matrix(net,precise,mask,False)
        if np.array_equal(f32,q):
            continue
        z32=result32(base,h,mask)
        w32,_=nr.winners(z32)
        assert np.array_equal(w32,f32.ravel())
        for i,j in np.argwhere(f32!=q):
            i,j=int(i),int(j)
            assert i!=j
            # Recalculate exactly the affected 5-row block in binary64.
            lo=i//5*5
            slots=np.arange(lo*115,(lo+5)*115)
            z64=net.scores(np.where(mask,precise[slots//115],precise[slots%115]))
            x=z32[i*115+j]
            y=z64[(i-lo)*115+j]
            growth=extensions(edges,i,j)
            scores=dict(**detail(x,f32[i,j],32),**detail(y,q[i,j],64))
            for direction,(a,b) in enumerate(((i,j),(j,i))):
                row,col=edges[a][0],edges[b][1]
                addr,target=lookup[row,col]
                kind="edited" if addr in edited else ("practice" if addr<300 else
                      ("monitor" if addr<415 else "reserved"))
                out.append(dict(panel=record["panel"],arm=arm,split=tag,i=i,j=j,
                                **scores,reverse=direction,row=row,col=col,
                                goal=target,kind=kind,extensions=growth,
                                old=int(f32[i,j]==target),new=int(q[i,j]==target)))
    assert len(out)==2*int(record["switches"])
    assert sum(r["kind"]=="edited" for r in out)==int(record["changed"])
    return out


def print_summary(rows):
    from collections import Counter
    unique=[r for r in rows if int(r["reverse"])==0]
    assert len(unique)*2==len(rows)
    print(len(unique),"changes mapped to",len(rows),"addresses")
    print("panels",sorted(Counter(r["kind"] for r in rows).items()))
    print("old and new correct",
          sorted(Counter((r["kind"],int(r["old"]),int(r["new"])) for r in rows).items()))
    print("extensible pairs",sum(int(r["extensions"])>0 for r in unique))
    print("max leads",*(max(float(r[f"margin{x}"]) for r in unique) for x in (32,64)))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("work",type=Path,nargs="*")
    a.add_argument("--write",action="store_true")
    args=a.parse_args()
    if not args.work:
        assert not args.write
        with FILE.open(encoding="ascii",newline="") as f:
            print_summary(list(csv.DictReader(f)))
        return
    assert len(args.work)==2 and all(p.is_absolute() for p in args.work)
    assert not args.write or not FILE.exists()
    t=time.monotonic()
    import torch
    import fourcorners_cases as first
    from fourcornersr import design
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with nr.OUT.open(encoding="ascii",newline="") as f:
        changed=[r for r in csv.DictReader(f) if int(r["switches"])]
    report=[]
    seen=set()
    with torch.no_grad():
        for c,stem,family,p in ((first,"fourcorners","first",args.work[0]),
                                (design(),"fourcornersr","fresh",args.work[1])):
            exp,_=nr.reference(stem,family)
            for r in changed:
                job=int(r["table"]),int(r["seed"]),r["arm"]
                if job in exp:
                    assert job not in seen
                    seen.add(job)
                    report.extend(locate(c,p,exp[job],r,t+900))
    assert len(seen)==len(changed)
    report.sort(key=lambda r:(r["panel"],r["arm"],r["split"],r["i"],r["j"],r["reverse"]))
    print_summary(report)
    if args.write:
        with FILE.open("x",encoding="ascii",newline="") as f:
            w=csv.DictWriter(f,list(report[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(report)
    with FILE.open(encoding="ascii",newline="") as f:
        prior=list(csv.DictReader(f))
    assert len(prior)==len(report)
    for x,y in zip(prior,report,strict=True):
        assert x.keys()==y.keys()
        for k in x:
            if k.startswith("margin"):
                assert float(x[k])==float(y[k])
            else:
                assert x[k]==str(y[k])
    print("seconds",round(time.monotonic()-t,3))


if __name__=="__main__":
    main()
