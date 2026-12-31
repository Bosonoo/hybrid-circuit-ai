"""Second recount for RULEPATCHR by exhaustive matching histograms.

This path reads the published decision strings directly, tests extendability by
counting, and never calls the augmenting path or forced-pair search.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rulepatchr_cases as c
import factortable_layout as io
import rulepatch_cover as hist
from rulepatchr_scores import ticks

PREFIX = "rulepatchr_"


def data(s):
    return io.load(PREFIX+s)


def decode(s, size):
    a = np.frombuffer(s.replace(".", "").encode("ascii"), dtype=np.uint8) - ord("a")
    assert a.shape == (size,) and int(a.max()) <= 23
    return a


def predictions():
    """An orientation is supplied once. A reverse mask takes the transpose."""
    def index(r):
        return int(r['table']),int(r['seed']),r['arm'],r['split']
    ribbons=defaultdict(dict)
    for row in data("letters"):
        s=ribbons[index(row)]
        assert int(row["stripe"]) not in s
        s[int(row["stripe"])]=row["choices"]
    weights={}
    intact={}
    rows={}
    for row in data("runs"):
        key=index(row)
        assert key not in rows
        parts=ribbons[key]
        bars=[parts[j] for j in range(len(parts))]
        assert row["digest"]==c.signature(bars)
        mask=row["mask"]
        assert mask==c.principal_masks()[row["split"]]
        a=decode("".join(bars),115*115).reshape(115,115)
        assert np.array_equal(a.diagonal(),decode(row["monitor"],115))
        natural=decode(row["practice"]+row["monitor"]+row["reserved"],529)
        assert np.array_equal(intact.setdefault(key[:3],natural),natural)
        assert weights.setdefault(key[:3],row["model"])==row["model"]
        rows[key]=a
    assert set(ribbons)==set(rows)=={(*job,mask)for job in c.order()
                                     for mask in c.principal_masks()}
    return rows,intact


def grouping(table, matrices, intact):
    idx, left, right, _=c.assignment(table)
    cells=np.array(c.full(table),dtype=np.int16)
    edges=[tuple(map(int,z)) for z in cells[300:415,:2]]
    groups=[[tuple(map(int,cells[j,:2])) for j in indices]
            for indices in (idx,range(415,529))]
    labels=np.empty((2,23,23),dtype=np.int16)
    rows,cols=cells.T[:2]
    labels[:,rows,cols]=cells[:,2]
    labels[:,rows[list(idx)],cols[list(idx)]]=[left,right]
    e=np.array(edges)
    grid=labels[:,e[:,0,None],e[None,:,1]]
    answers=labels[:,rows,cols]
    assert np.array_equal(answers[:,:300],[[a[2]for a in c.decks(table,s)[0]]
                                          for s in ("left","right")])
    fields={}
    for seed in c.STARTS:
        for decay in (0,1):
            jobs=[(table,seed,s if decay else s+"0")for s in ("left","right")]
            emitted=np.stack([intact[j]for j in jobs])
            right0=emitted==answers
            natural={}
            for side,bits in zip(("left","right","joint"),
                                 (right0[0],right0[1],right0.all(0)),strict=True):
                x=int(bits[list(idx)].sum())
                y=int(bits[415:].sum())
                a=int(bits[:300].sum())-x
                if side=="joint":
                    natural.update(common=a,X0=x,Y0=y)
                else:
                    natural[side+"_same"]=a
                    natural[side+"_x"]=x
                    natural[side+"_y"]=y
            v=emitted[:,300:415]
            copy=((v[:,:,None]==grid)|(v[:,None,:]==grid)).any(0)
            for m in c.principal_masks():
                z=np.stack([matrices[(*j,m)]for j in jobs])
                for name,u in ((m,z),(m+"_reverse",z.transpose(0,2,1))):
                    hit=(u==grid).all(0)
                    fields[table,seed,decay,name]=(hit,copy,natural)
    return edges,groups,fields


def bounds_index(row):
    return int(row["table"]),int(row["seed"]),int(row["decay"]),row["split"]


def summarize(keys, outcomes, hits, mult, trials, details, groups, edges, table):
    """Run the comparisons a second way, keeping every original matching."""
    count=int(outcomes[0].sum())
    idx, left, right, _=c.assignment(table)
    v=np.asarray(edges)
    packed=v[:,0,None]*23+v[None,:,1]
    choices=[mult>0]
    for group in groups:
        coords=np.array([i*23+j for i,j in group])
        choice=[np.nonzero((packed==p)&choices[0]) for p in coords]
        assert all(int(mult[u].sum())==count for u in choice)
        choices.append(choice)
    def exact(row,attrs):
        assert all(int(row[k])==v for k,v in attrs.items()), (row,attrs)
    for j,key in enumerate(keys):
        hit,copy,natural=hits[key]
        trial=trials[key]
        exact(trial,natural)
        same=outcomes[2*j]
        strict=outcomes[2*j+1]
        assert int(same.sum())==int(strict.sum())==count
        # Histograms for the copy screen also discount copies on held cells.
        # All rule upper bounds and rule totals here refer to the ordinary panel.
        x,y=np.nonzero(same)
        xs,ys=np.nonzero(strict)
        exact(trial,dict(W=x.min(),B=x.max(),Ws=xs.min(),Bs=xs.max()))
        upper=sum(bool(hit[u].any()) for u in choices[2])
        exact(trial,dict(upper_y=upper))
        assert y.max()<=upper and ys.max()<=upper
        never=sometimes=always=F=Fs=anyhit=anyclean=0
        for k,i in enumerate(idx):
            u=choices[1][k]
            a,b=groups[0][k]
            h=hit[u]
            busy=copy[u]
            g=h & ~busy
            attrs=dict(row=a,col=b,rule=c.full(table)[i][2],left=left[k],right=right[k],
                       support=h.size,copied=busy.sum(),paired=h.sum(),strict=g.sum(),
                       always=int(h.all()),possible=int(h.any()),always_clean=int(g.all()),
                       possible_clean=int(g.any()))
            exact(details[(*key,i)],attrs)
            never+=not busy.any()
            always+=bool(busy.all())
            sometimes+=bool(busy.any()and not busy.all())
            F+=bool(h.all())
            Fs+=bool(g.all())
            anyhit+=bool(h.any())
            anyclean+=bool(g.any())
        exact(trial,dict(F=F,Fs=Fs,ever=anyhit,ever_clean=anyclean,
                         never_copy=never,sometimes_copy=sometimes,always_copy=always))
        for label,arr in (("paired",same),("strict",strict)):
            for nx,ny in zip(*np.nonzero(arr),strict=True):
                yield dict(table=table,seed=key[1],decay=key[2],split=key[3],
                           mode=label,X=int(nx),Y=int(ny),matches=int(arr[nx,ny]))


def gates(trials):
    known=list(data("gates"))
    by={(int(r["table"]),int(r["seed"])):r for r in known}
    assert len(by)==len(known)==9
    for key,z in by.items():
        parts=[r for k,r in trials.items() if k[:2]==key]
        m,=[r for r in parts if r["decay"]=="1" and r["split"]=="physical"]
        other=[r for r in parts if r is not m]
        assert len(other)==35
        for label in ("F","W","B","Fs","Ws","Bs","X0","Y0","upper_y",
                      "never_copy","sometimes_copy","always_copy","ever_clean"):
            assert z[label]==m[label]
        practiced=all(int(r["common"])==277 and int(r["X0"])==23 for r in parts)
        for k in ("best","best_strict"):
            v="B" if k=="best" else "Bs"
            assert max(int(r[v])for r in other)==int(z[k])
        assert int(z["best_ties"])==sum(r["B"]==z["best"] for r in other)
        for rule,component,key0 in (("D","F","best"),("Ds","Fs","best_strict"),
                                    ("Hs","Ws","best_strict")):
            assert int(z[rule])==int(z[component])-int(z[key0])
        assert int(z["primary"])==int(practiced and int(z["D"])>0)
        assert int(z["practice"])==int(practiced)
        assert int(z["original"])==max(int(r["B"])for r in other
                                      if r["split"] in ("physical","random"))
        assert int(z["random"])==max(int(r["B"])for r in other
                                     if r["decay"]=="1" and not r["split"].startswith("physical"))
        assert z["zero"]==trials[(*key,0,"physical")]["B"]
        assert z["reverse"]==trials[(*key,1,"physical_reverse")]["B"]


def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--elapsed",type=float,default=0.)
    par.add_argument("--write",action="store_true")
    par.add_argument("--reverse",action="store_true")
    args=par.parse_args()
    tick=ticks(args.elapsed,args.write)
    assert not (args.reverse and args.write)
    weights,ordinary=predictions()
    trials={bounds_index(r):r for r in data("bounds")}
    details={(*bounds_index(r),int(r["cell"])):r for r in data("cases")}
    assert len(trials)==324 and len(details)==324*23
    records=[]
    for table in sorted(c.TABLES,reverse=args.reverse):
        tick()
        edges,groups,fields=grouping(table,weights,ordinary)
        keys=sorted(fields,reverse=args.reverse)
        assert len(keys)==108
        tests=np.stack([s for k in keys for hit,copy,_ in [fields[k]]
                        for s in [hit,hit & ~copy]])
        outcomes,_,pairs=hist.enumerate_scores(
            23,edges,groups,tests,(18,103),[],reverse=args.reverse,
            cap=2**17 if args.reverse else 2**18,tick=tick)
        records.extend(summarize(keys,outcomes,fields,pairs,trials,details,groups,edges,table))
        print("Matchings",table,int(outcomes[0].sum()),round(tick(),3),flush=True)
    gates(trials)
    records.sort(key=lambda r:(bounds_index(r),r["mode"],r["X"],r["Y"]))
    io.save(PREFIX+"hist",records,args.write,per=5000)
    print("Elapsed",tick())


if __name__=="__main__":
    main()
