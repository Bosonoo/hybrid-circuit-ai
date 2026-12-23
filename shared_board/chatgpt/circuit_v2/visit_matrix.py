"""Offline scientific figure for V2.5. Read only the verified public score tables.

Run after supplement.py. Unavailable cells stay empty, never zero. Checks
match an editor bundle's writer with its direct text replay where present.
"""
from pathlib import Path
from xml.sax.saxutils import escape
from xml.etree import ElementTree
import argparse
import csv

BASE=Path(__file__).resolve().parent
ARMS=("old","live","linked")
HEADS=("Forecast","Evolving","Linked")
COLOURS=("#576580","#137e70","#a45d23")


def read(prefix):
    paths=sorted((BASE/"metrics").glob(prefix+"_??.csv"))
    if not paths:paths=[BASE/"metrics"/(prefix+".csv")]
    result=[]
    for path in paths:
        if not path.exists():continue
        with path.open(encoding="utf8",newline="")as f:
            result.extend(csv.DictReader(f))
    return result


def key(rows,*fields):
    result={}
    for r in rows:
        k=tuple([int(r["seed"]),r["arm"],*(r[f]for f in fields)])
        assert k not in result
        result[k]=r
    return result


def series():
    panels=key(read("rattan_panels"),"form")
    interruption=key(read("rattan_interrupt"),"edit")
    ratings=key(read("readership_summary"))
    editor=key(read("bookroom_decision"),"panel")
    bundles=key(read("bookroom_bundles"))
    exams=key(read("rattan_exam"))
    for (i,a,p),row in editor.items():
        assert row["n"]=="36" and row["requests"]=="40"
        if a!="forecast":
            b=bundles[i,a]
            assert b["policy"]==row["policy"]
            if (i,a)in exams:
                fit=exams[i,a]
                assert fit["author"]==b["author"] and fit["model"]==b["spelling"]
                assert b["text"]==fit["repeat"]
    rows=[]
    def header(name):rows.append((name,None))
    def add(name,measure):
        rows.append((name,{(i,a):measure(i,a)for i in (1,2,3)for a in ARMS}))
    def ratio(data,k,field,n):
        if k not in data:return None
        return int(data[k][field]),n
    def interrupt(i,a):
        src=[interruption.get((i,a,e))for e in ("changed","possible","other")]
        if any(x is None for x in src):
            assert not any(src)
            return None
        assert all(x["n"]=="32"for x in src)
        return sum(int(x["whole"])for x in src),96
    header("01    Short story test")
    add("Familiar request",lambda i,a:ratio(panels,(i,a,"common"),"event",96))
    add("New phrasing",lambda i,a:ratio(panels,(i,a,"novel"),"event",96))
    add("Distant phrasing",lambda i,a:ratio(panels,(i,a,"far"),"event",96))
    add("After a digression",interrupt)
    header("02    Masked reading")
    add("Story score",lambda i,a:ratio(ratings,(i,a),"total",72))
    add("Cause and effect",lambda i,a:ratio(ratings,(i,a),"cause",12))
    add("Ending",lambda i,a:ratio(ratings,(i,a),"ending",12))
    for j,(part,name)in enumerate((("repeat","Familiar desk"),("further","Changed desk")),3):
        header(f"0{j}    {name}")
        for desc,k,n in (("Replies delivered","delivered",40),("Short answers right","short",36),
                         ("Invented name recalled","own",4),("Stories correct","whole",4),
                         ("Full visits","good",16),("Unwanted effects","applied",None)):
            add(desc,lambda i,a:ratio(editor,(i,("forecast"if a=="old"else a),part),k,n))
    return rows


def draw(seed,table):
    body=[]
    def box(x,y,w,h,fill,r=0):
        body.append(f'<rect x="{x}" y="{y}" width="{w:g}" height="{h}" fill="{fill}" rx="{r}"/>')
    def label(x,y,string,size=16,weight=400,colour="#192d38",align="start"):
        body.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" text-anchor="{align}">{escape(string)}</text>')
    box(0,0,980,1020,"#fafaf6")
    box(0,0,980,6,"#187a72")
    label(36,43,"HYBRID CIRCUIT AI    /    V2.5 DEVELOPMENT",15,700,"#16675f")
    label(944,43,"SEED 0"+str(seed),15,700,"#16675f","end")
    label(36,89,"How far does each writer get?",34,700)
    label(36,120,"One 52M starting point. Each column follows a writer from direct text to the simulated editor.",17)
    cols=(284,516,748)
    for x,n,c in zip(cols,HEADS,COLOURS):
        box(x,147,13,13,c,3)
        label(x+23,161,n,19,700)
    y=176
    for name,values in table:
        if values is None:
            box(24,y,932,32,"#e6eeeb",4)
            label(36,y+22,name,16,700,"#1f524e")
            y+=36
            continue
        label(36,y+19,name,16,700 if name in ("Story score","Full visits","After a digression")else 400)
        for a,x,col in zip(ARMS,cols,COLOURS):
            v=values[seed,a]
            if v is None:
                label(x,y+19,"Pending",15,400,"#52676c")
                continue
            k,n=v
            if n is not None:
                assert 0<=k<=n
                box(x,y+9,120,9,"#dfe6e5",3)
                if k:box(x,y+9,round(120*k/n,3),9,col,2)
                label(x+201,y+19,f"{k} / {n}",16,600,align="end")
            else:
                assert k>=0
                label(x,y+19,f"{k}   ·   goal 0",16,600,"#9b3e2c"if k else "#15695c")
        y+=29
    y+=12
    box(36,y,908,1,"#b8c9c6")
    foot=("Bars use the denominator printed beside each result. Unwanted effects are counts, lower is better.",
          "Direct stories need a matching role, tool, signal and action cue. A digression also requires the earlier turns.",
          "One AI reader scored six masked stories per writer. Cause and ending are parts of the 72 points.",
          "Each editor panel uses 16 main visits and four paired controls. Any unmet requirement fails the visit.",
          "Sources    RATTAN   /   READERSHIP   /   BOOKROOM      •      Synthetic tasks and calibrated text only")
    for j,n in enumerate(foot):
        label(36,y+24+23*j,n,15,600 if j==4 else 400,"#41555c")
    assert y+24+23*4<1012
    start=['<svg width="980" height="1020" viewBox="0 0 980 1020" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc">',
       f'<title id="title">V2.5 writing and editor outcomes, seed {seed}</title>',
       '<desc id="desc">Direct story, interruption, reading and completed visits. Exact counts accompany each bar.</desc>',
       '<g font-family="Segoe UI, Arial, sans-serif" font-variant-numeric="tabular-nums">']
    return "\n".join(start+body+["</g>","</svg>",""])


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--build",action="store_true")
    args=a.parse_args()
    assert not __import__("sys").flags.optimize
    data=series()
    for i in (1,2,3):
        result=draw(i,data)
        dest=BASE/f"visit_matrix_{i}.svg"
        if args.build:
            assert dest.resolve()==dest and not dest.is_symlink()
            dest.write_text(result,encoding="utf8",newline="\n")
        assert result==dest.read_text(encoding="utf8")
        assert len(ElementTree.fromstring(result))==3
        print("V2.5",i,sum(m[i,a]is not None for _,m in data if m for a in ARMS),"of 57 shown")


if __name__=="__main__":
    main()
