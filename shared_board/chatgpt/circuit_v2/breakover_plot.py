"""A public, deterministic picture of cumulative retention and paired accuracy.

Run after breakover_scores. Supply --build once, omit it for byte verification.
No private root, checkpoint, installed plotting library or network required.
"""
from pathlib import Path
import argparse
import csv
import hashlib
from html import escape
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parent/"metrics"
FILE=ROOT/"breakover_retention.svg"
STEPS=(0,1,2,4,8,16)
KEYS=("continuous","cut")
FITS=("rich","grurich")
TINT=("#276294","#b74622")


def tables(name,where):
    for p in sorted(where.glob("breakover_"+name+"_*.csv")):
        with p.open(encoding="utf-8",newline="") as f:
            yield from csv.DictReader(f)


def extract(where):
    answer={}
    for r in tables("outcomes",where):
        if not (r["panel"]=="other" and r["arm"]=="shared" and r["commit"]=="-1"
                and r["mode"] in KEYS and r["topic"] in ("start","person")):
            continue
        step=int(r["step"])
        assert (step==0)==(r["topic"]=="start") and step in STEPS
        tag=(r["reader"],int(r["seed"]),r["mode"],step)
        value=float(r["retained"])
        assert tag not in answer and int(r["finished_record"])==1 and 0<=value<=1
        assert 0<=float(r["err"])<.000003 and int(r["pairs"])<=128
        answer[tag]=(value,int(r["pairs"]),int(r["replayed"]))
    assert answer
    seen=set()
    for r in tables("decision",where):
        if r["arm"]!="shared":
            continue
        k,i=r["reader"],int(r["seed"])
        assert (k,i) not in seen
        seen.add((k,i))
        for col,mode in zip(("plain","cut"),KEYS,strict=True):
            assert answer[k,i,mode,8][1]==int(r[col])
            assert answer[k,i,mode,0][0]==1.
            for n in STEPS:
                assert answer[k,i,mode,n][2]==int(r["replayed"])
    assert len(answer)==12*len(seen)
    return answer


def render(db):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="766" viewBox="0 0 1080 766" '
         'role="img" aria-labelledby="label info">',
         '<title id="label">Retention during unrelated messages</title>',
         '<desc id="info">The top three charts show circuit fits and the bottom three show GRU fits. '
         'Each panel compares the unmodified write rate to suppressing rates below half. '
         'Labels below show complete paired histories after eight messages.</desc>',
         '<rect width="1080" height="766" fill="#f7f8f6"/>',
         '<g font-family="Arial, sans-serif" fill="#192e3b">']
    def text(x,y,t,size=14,col="#192e3b",weight=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{col}">{escape(t)}</text>')
    def line(x0,x1,y,c="#d8e1e6",w=1):
        out.append(f'<path d="M{x0},{y} H{x1}" stroke="{c}" stroke-width="{w}"/>')
    text(26,39,"How much of an earlier spelling survives?",27,weight=700)
    text(27,70,"Mean fraction retained on the row most used to recall the suggestion. Each point covers 256 histories.",16)
    for x,c,t in zip((28,270),TINT,("Ordinary writes","Skip writes below 0.5"),strict=True):
        line(x,x+32,101,c,4)
        text(x+44,106,t,16,c,700)
    text(1050,106,"Shared write permission  /  Unfamiliar people",14,"#435968",anchor="end")
    for n,k in enumerate(FITS):
        y=125+276*n
        for i in range(1,4):
            x=24+(i-1)*346
            out.append(f'<rect x="{x}" y="{y}" width="337" height="265" rx="9" fill="#ffffff" stroke="#dbe2e3"/>')
            text(x+16,y+27,("Circuit" if not n else "GRU")+"   /   seed "+str(i),17,weight=700)
            if (k,i,KEYS[0],0) not in db:
                text(x+17,y+124,"Pending measurement",16,"#617480")
                continue
            if not db[k,i,KEYS[0],0][2]:
                text(x+318,y+26,"Replay pending",13,"#844416",anchor="end")
            points=[x+56+52*j for j in range(6)]
            for t in (0,.5,1):
                yy=int(y+172-120*t)
                line(x+54,x+318,yy)
                text(x+45,yy+5,f"{t:.0%}",12,"#506471",anchor="end")
            for X,v in zip(points,STEPS,strict=True):
                text(X,y+192,str(v),13,"#506471",anchor="middle")
            for mode,c in zip(KEYS,TINT,strict=True):
                ys=[y+172-120*db[k,i,mode,t][0] for t in STEPS]
                path=" ".join(f"{u},{v:.3f}" for u,v in zip(points,ys,strict=True))
                style=' stroke-dasharray="7 4"' if mode=="cut" else ""
                out.append(f'<polyline points="{path}" fill="none" stroke="{c}" stroke-width="2.7"{style}/>')
                for X,Y,v in zip(points,ys,STEPS,strict=True):
                    colour="#ffffff" if mode=="cut" else c
                    out.append(f'<circle cx="{X}" cy="{Y:.3f}" r="3.3" fill="{colour}" stroke="{c}" '
                               f'stroke-width="2"><title>{v} messages, {mode}, {db[k,i,mode,v][0]:.2%} retained</title></circle>')
            line(x+16,x+320,y+207)
            text(x+15,y+231,"Complete after 8",14,weight=700)
            for j,mode in enumerate(KEYS):
                text(x+210+98*j,y+232,str(db[k,i,mode,8][1])+"/128",16,TINT[j],700,"end")
            text(x+15,y+252,"Both decisions and all five answers",13,"#506471")
    text(26,704,"Horizontal axis shows the number of intervening messages, at the six measured intervals.",15,weight=700)
    text(26,730,"The selected row can change with the question. A surviving voltage alone does not guarantee a correct answer.",14)
    text(26,752,"BREAKOVER   /   Fixed weights   /   Selective writes also apply to earlier deposits and later corrections.",13,"#435968")
    payload=("\n".join([*out,"</g></svg>"])+"\n").encode()
    tree=ElementTree.fromstring(payload)
    assert len(tree.findall(".//{*}circle"))==len(db)
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    opts=parser.parse_args()
    assert __debug__
    db=extract(ROOT)
    payload=render(db)
    if opts.build:
        FILE.write_bytes(payload)
    assert FILE.read_bytes().replace(b"\r\n",b"\n")==payload
    print(len(db),"points",hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    main()
