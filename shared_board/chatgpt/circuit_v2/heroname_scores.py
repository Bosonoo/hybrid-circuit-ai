"""HERONAME. Only bounded measurements and equality codes leave the private archive."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from writelink_scores import g,stamp
from rattan_scores import report,ROOT,digest,Tokenizer,read
from test_heroname_public import table,compute,FORMS


def collect():
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    t=defaultdict(list)
    for r in table("firsttell","runs"):
        i,a=r["seed"],r["arm"]
        base=ROOT/(f"v2firsttell{i}"if a!="normal"else f"v2braidr{i}")/("twice"if a=="normal"else a)
        for k in ("exam","replay"):assert digest(base/(k+".json"))==r[k]
        p=read(base/"replay.json")["proof"]
        assert p==read(base/"exam.json")["proof"]and p["net"]==r["brain"]
        legal=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        for f in FORMS:
            code={"":0}
            def ident(x):return code.setdefault(x,len(code))
            for d in range(4):
                site=f+"_"+str(d)
                file=base/(site+".json")
                assert digest(file)==p["panels"][site]
                results=g.reveal(read(file),tok,legal)
                for m,(s,n)in enumerate(zip(results["story"],results["name"],strict=True)):
                    j=m+12*int(f=="far")
                    z=g.cases.scene("common"if f=="return"else f,j,d)
                    who=g.c.name(s["text"],z["setup"]+" "+z["ask"][0])
                    issued=g.c.words(n["text"])
                    start=g.c.words(s["text"])
                    same=0
                    if who:
                        assert start[0]==who
                        for l,q in zip(start,issued):
                            if l!=q:break
                            same+=1
                    ended=int(s["reason"]=="end")
                    exact=ended*g.grade.short(n,who)if who else 0
                    t["items"].append(dict(seed=i,arm=a,form=f,j=j,d=d,
                        chosen=ident(who),lead=ident(issued[0]if issued else""),
                        stop=int(n["reason"]=="end"),count=len(issued),tokens=len(n["ids"]),
                        mentioned=int(bool(who)and who in issued),same=same,
                        alone=int(bool(who)and g.c.short(n["text"])==who),
                        name=exact,ended=ended,names=stamp(n),fingerprint=g.c.signature(s["ids"])))
    original={(x["seed"],x["arm"],x["form"],x["j"],x["d"]):x for x in table("firsttell","items")}
    for r in t["items"]:
        ref=original[r["seed"],r["arm"],r["form"],r["j"],r["d"]]
        for k in ("job","hello","event"):r[k]=ref[k]
    compute(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),900):
            report.output("heroname_%s_%03d.csv"%(k,j//900+1),rows[j:j+900])
    print("HERONAME",len(t["items"]),t["decision"])


if __name__=="__main__":emit()
