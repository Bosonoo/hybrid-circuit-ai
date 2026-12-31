"""SCOREPOOL | Generate aggregate data for every panel of both designs.

Use -I -B -S for a standard library read of the archived decisions.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcornersr as p
import factortable_layout as io


def vals(row,cols):
    return [int(row[x])for x in cols.split()]


def pair(row):
    return tuple(vals(row,"table seed"))


def key(row):
    return (*pair(row),int(row["decay"]),row["split"])


def one(c,cohort,letters,source,folder=io.FILES):
    get=lambda f:list(io.load("scorepool_"+cohort+"_"+f,folder=folder))
    rows=get("counts")
    counts={key(r):r for r in rows}
    groups=get("groups")
    summary={pair(r):r for r in groups}
    entries=get("freq")
    frequencies={(*key(r),r["mode"]):vals(r,"d0 d1 d2 d3 d4 d5 d6 d7 d8") for r in entries}
    assert len(counts)==len(rows)==396 and len(summary)==len(groups)==9
    assert len(entries)==len(frequencies)==4*396
    bypart=defaultdict(Counter)
    for r in io.load(source+"patterns",folder=folder):
        j=int(r["pattern"])
        k=(*key(r),r["mode"])
        assert j not in bypart[k] and j.bit_count()==int(r["complete"])
        bypart[k][j]=int(r["matches"])
    assert len(bypart)==3*396
    for k,v in counts.items():
        n=int(v["N"])
        complete=frequencies[k+("complete",)]
        eligible=frequencies[k+("eligible",)]
        both=frequencies[k+("both",)]
        alln=frequencies[k+("all",)]
        assert sum(alln)==6*n and alln[-1]==int(v["U8"])
        assert all(w<=min(i,j) and max(i,j)<=y for w,i,j,y in
                   zip(both,complete,eligible,alln,strict=True))
        for seq,mode in ((both,"strict"),(eligible,"eligible"),(complete,"paired")):
            h=bypart[k+(mode,)]
            assert sum(h.values())==n
            assert sum(j.bit_count()*a for j,a in h.items())==sum(seq)
        assert sum(complete)==int(v["complete"])
        assert sum(complete[1:])==int(v["some"])
        assert sum(j*a for j,a in enumerate(complete))==int(v["individuals"])
        assert complete[8]==int(v["H8"])<=alln[8]
        for suffix,letter in (("","k"),("R","r")):
            seq=[int(v[letter+str(z)])for z in range(7)]
            assert sum(seq)==n
            assert n-seq[0]==int(v[suffix+"A8"])
            assert max(z for z,x in enumerate(seq) if x)==int(v[suffix+"B8"])
            assert sum(j*w for j,w in enumerate(seq))==int(v[suffix+"H8"])<=int(v[suffix+"U8"])
        assert all(int(v["R"+z])<=int(v[z]) for z in ("A8","B8","H8","U8"))
    out=defaultdict(list)
    for a,t in enumerate(c.TABLES):
        for b,s in enumerate(c.STARTS,1):
            tag=letters[a]+str(b)
            k=t,s,1,"physical"
            r=summary[t,s]
            main=counts[k]
            columns="N complete some individuals U8 H8 B8 A8 RU8 RH8 RB8 RA8"
            data=vals(r,columns)
            assert data==vals(main,columns)
            n,f,some,z,u,h,bs,at,ru,rh,rb,ra=data
            others=[v for j,v in counts.items() if j[:2]==k[:2] and j!=k]
            assert len(others)==43
            alt,robust=[max(int(v[code]) for v in others) for code in ("A8","RA8")]
            assert [alt,robust]==vals(r,"best robust_best")
            assert int(r["met"])==int(at>alt and r["practice"]==r["clear"]=="1")
            out["ydominance"].append([tag,n,bs,at,alt,h,u,f"{100*at/n:.2f}",
                                      f"{100*h/u:.2f}" if u else "n/a"])
            out["yrobust"].append([tag,n,rb,ra,robust,rh,ru,int(r["met"])])
            out["yindividual"].append([tag,f,some,z,8*f,
                            f"{100*z/(8*f):.2f}" if f else "n/a"])
            out["yfrequency"].append([tag,*frequencies[k+("complete",)]])
    return dict(out)


def check(output,figs):
    assert set(output)=={r["checked"] for r in figs.values()}
    for r in figs.values():
        assert r["data"]==output[r["checked"]],r["checked"]


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json",action="store_true")
    ap.add_argument("--original-only",action="store_true")
    ap.add_argument("--check",type=Path)
    args=ap.parse_args()
    data=one(p.old,"first","GHI","fourcorners_")
    if not args.original_only:
        later=one(p.design(),"fresh","JKL",p.PREFIX)
        for key,items in later.items():
            data[key].extend(items)
    if args.check:
        check(data,json.loads(args.check.read_bytes()))
        print("Verified",len(data),"blocks",file=sys.stderr)
    if args.json:
        print(json.dumps(data,sort_keys=True))
    else:
        for key,rows in data.items():
            print(key,len(rows))
            for row in rows:
                print(*row)
