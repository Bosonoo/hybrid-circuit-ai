"""FOURCORNERSR | Rebuild a review sheet from the registered counts.

Use -I -B -S. No private inputs. Optional --development points to the
'study' directory of the older G, H, I archive. The default reads J, K, L.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcornersr as study
import factortable_layout as io


def key(row):
    return int(row["table"]),int(row["seed"])


def dims(row):
    return (*key(row),int(row["decay"]),row["split"])


def nums(row,labels):
    return [int(row[z]) for z in labels.split()]


def read(base=None):
    if base is None:
        folder=io.FILES
        c,stem,names=study.design(),study.PREFIX,"JKL"
        assert c.signature(c.design())==study.DESIGN
    else:
        folder=base/"metrics"
        c,stem,names=study.old,"fourcorners_","GHI"
    get=lambda f:list(io.load(stem+f,folder=folder))
    per=get("away_counts")
    series={dims(r):r for r in per}
    chosen=get("away_summary")
    groups={key(r):r for r in chosen}
    assert len(groups)==len(chosen)==9 and len(per)==len(series)==396
    old={(*key(r),int(r["controls"]),r["mode"]):r for r in get("gates")}
    raw={dims(r):r for r in get("bounds")}
    assert len(old)==36 and set(raw)==set(series)
    freq=defaultdict(Counter)
    for r in get("patterns"):
        k=(*dims(r),r["mode"])
        n=int(r["pattern"])
        assert n not in freq[k] and n.bit_count()==int(r["complete"])
        freq[k][n]=int(r["matches"])
    assert len(freq)==1188
    for k,r in series.items():
        n,a,b,h,u=nums(r,"N A B H U")
        f=freq[k+("strict",)]
        e=freq[k+("eligible",)]
        assert n==sum(e.values())==sum(f.values()) and a==n-f[0]
        assert b==max(x.bit_count() for x in f)
        assert h==sum(x.bit_count()*y for x,y in f.items())
        assert u==sum(x.bit_count()*y for x,y in e.items())
        assert h==sum(int(r[f"hit{i}"]) for i in range(6))<=u<=6*n
    largest=defaultdict(int)
    for r in get("hist"):
        if r["mode"]=="paired":
            k=dims(r)
            largest[k]=max(largest[k],int(r["Y"]))
    assert set(largest)==set(series)
    out=defaultdict(list)
    success=all(int(r["practice"])==4 and int(r["unclear"])==0 for r in chosen)
    for i,t in enumerate(c.TABLES):
        draw=next(z for z in range(100) if c.seed("table",z)==t)
        out["xdraw"].append([names[i],draw,t,c.seed("block",draw),c.seed("label",draw),i+1,c.STARTS[i]])
        for l,v in enumerate(c.BLOCKS[t],1):
            out["xpositions"].append([names[i]+str(l),*v])
        for j,s in enumerate(c.STARTS,1):
            main=t,s,1,"physical"
            r=groups[t,s]
            tag=names[i]+str(j)
            assert tag==r["pair"]
            n,a,b,h,u=nums(r,"N A B H U")
            assert [n,a,b,h,u]==nums(series[main],"N A B H U")
            assert int(r["U0"])==int(series[t,s,0,"physical"]["U"])
            others=[series[k] for k in series if k!=main and k[:2]==(t,s)]
            assert len(others)==43
            ma=max(int(z["A"]) for z in others)
            mb=max(int(z["B"]) for z in others)
            assert [ma,mb]==nums(r,"maxA maxB")
            flags=nums(r,"primary majority strength controls_zero")
            assert flags==[int(success and a>ma and b>mb),int(a*2>n),int(h>6*ma),int(mb==0)]
            out["xrate"].append([tag,n,b,mb,a,ma,h,u,f"{100*a/n:.2f}",
                                 f"{100*h/u:.2f}" if u else "n/a"])
            out["xchecks"].append([tag,int(r["practice"]),int(r["unclear"]),*flags,u,int(r["U0"])])
            f,w,z,rival,f4,w4,b4,rival4,met=nums(old[t,s,35,"paired"],
                    "F1 W1 B1 C1 F4 W4 B4 C4 met")
            assert met==int(int(r["practice"])==4 and f>rival and w4>=1)
            out["xearlier"].append([tag,f,w,z,rival,f4,w4,b4,rival4,met,
                                  int(raw[main]["Y0"]),largest[main]])
            s0=old[t,s,43,"strict"]
            assert b==int(s0["B4"]) and mb==int(s0["C4"])
            out["xstrict"].append([tag,*nums(s0,"F1 W1 B1 C1 F4 W4 B4 C4"),
                                    *nums(old[t,s,43,"paired"],"C1 C4")])
    return dict(out)


def check(out,figures):
    keys=set()
    for entry in figures.values():
        if "checked" in entry:
            k=entry["checked"]
            assert out[k]==entry["data"],k
            keys.add(k)
    assert keys==set(out)


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions")
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--json",action="store_true")
    par.add_argument("--check",type=Path)
    par.add_argument("--development",type=Path)
    args=par.parse_args()
    data=read(args.development)
    if args.check:
        check(data,json.loads(args.check.read_bytes()))
        print("Verified",len(data),"blocks",file=sys.stderr)
    if args.json:
        print(json.dumps(data,sort_keys=True))
    else:
        for k,rows in data.items():
            print(k,len(rows))
            for v in rows:
                print(*v)
